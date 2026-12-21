# -*- coding: utf-8 -*-
"""Per-step reward calculator.

Reward sources, in order of intended magnitude:

  Milestone rewards (directed, large, sparse) — the PRIMARY signal:
    ANY fresh 0->1 transition of a flag in gym_env._DERIVED_FLAG_TABLE, ANY
    new pokedex species (seen/owned), ANY party level gained, and ANY new
    key item pay reward UNCONDITIONALLY — regardless of whether a stage's
    `goals` list happens to mention that specific flag/species/level. This
    is deliberate: a hand-picked per-stage goal list doesn't scale (every
    new stage would need a human to look up the right flag number), and it
    caps what the agent can ever be rewarded for to what a human already
    anticipated. Making the whole curated table reward-eligible everywhere
    means the agent can pick up on ANY story-progress event it stumbles
    into while exploring, not just the one thing a stage config names — the
    same mechanism that pays for "get the starter" also pays for "give the
    egg back to Elm" and "beat the first gym", with zero additional config.
    A stage's own `goals` list still exists, but only drives termination /
    success-rate metrics for that stage (see goals.py) — it no longer gates
    reward. `map`-type goals are the one deliberate exception: reaching a
    SPECIFIC coordinate has no way to be "general" (there's no generic
    signal for "this location matters") so `map_goal_reward` still only
    pays for a stage's explicitly configured target, same as before.
    These are sized an order of magnitude above the exploration/battle
    terms below so grabbing a milestone dominates regardless of how long
    novelty has had to accumulate. Re-fires DEPLETE, though: every episode
    restarts from the same save-state, so each milestone fires again every
    episode, and at full price the first one on the corridor is an annuity
    the policy can farm forever (observed 2026-07-11: "talked_to_mom",
    +500/episode, agent never left the house). Each fire is therefore
    scaled by 1/sqrt(1 + prior_episode_fire_count) from the run-wide
    archive — run-first fires pay in full, farmed re-fires decay toward
    (but never reach) zero, exactly the frontier-novelty rule applied to
    milestones.

  Battle progress (capped, decaying) — SECONDARY, "some battling is good,
  farming isn't":
    entering a battle and knocking out the opponent each pay a small
    bonus, first-per-map-per-type with per-(map,type) decay. Wild and
    trainer battles are clamped to INDEPENDENT per-episode pools
    (`battle_reward_episode_cap` / `trainer_battle_reward_episode_cap`) so
    a long episode of wild grinding can never crowd out a rarer, harder
    trainer fight's budget (or vice versa) — each plateaus in value on its
    own terms while the party still has room to level up on wild
    encounters for as long as the episode runs.

  Level-up (small, dense):
    r += level_up_reward per total party level gained this episode.

  Exploration (per-episode curiosity — the exploration DRIVE):
    frontier novelty: a flat `frontier_novelty_bonus` for the first step
    onto each cell THIS EPISODE (the per-episode gate stops within-episode
    wiggling from farming). By default there is NO cross-episode decay and
    NO lifelong scaling: every episode is its own exploration problem, so covering
    genuinely-new-this-episode ground always pays the same and the only way
    to earn MORE is to reach further than you have this episode. This is a
    deliberate design choice (2026-07-16 rebuild): reward a transferable
    "keep finding new ground" skill, not a policy that memorises a single
    training-wide golden path. The prior design (run-wide 1/sqrt(visits)
    decay + a floor) inverted the incentive — the floor made re-sweeping
    the known region a permanent ~2/cell annuity that out-paid discovering
    a new region, so the agent camped one bank and never crossed.
    An OPTIONAL NGU lifelong term (`frontier_lifelong_decay`, default off)
    re-introduces a floor plus a 1/sqrt(1 + completed-episode reaches)
    multiplier, counted independently for honest and seeded episodes — the
    one place that uses training-wide global knowledge — for when pure
    per-episode coverage plateaus; it is pure reward-shaping (never in the
    observation, never teleports the agent).
    new-map / new-bank: flat `new_map_reward` for the first entry to a map
    this episode, plus a larger `new_bank_reward` the first time a whole
    new BANK (region) is entered — so pushing the frontier into new
    territory always beats re-covering the known region. Both flat and
    episodic (no run-wide decay).
    The policy also sees an egocentric per-episode visited mask
    (screen_visited, a grid layer) so it can perceive "which nearby cells are still
    fresh this episode" directly instead of only inferring it from reward.

  Step penalty (constant, small):
    time pressure — keeps grinding/wandering after a milestone from being
    free, without being large enough to make the agent rush past a
    milestone it hasn't reached yet.

  Whiteout: one-shot penalty on party HP -> 0.

  Stagnation truncation (not a reward — an episode-budget rule):
    if `stagnation_truncation_steps` consecutive free-walking steps (not
    scripted, not in battle) pass without claiming a single
    first-this-episode cell, the episode is truncated (time-limit
    semantics — bootstrapped, NOT a terminal). No behaviour is punished;
    compute is just reallocated: an absorbed policy (wall-bumping,
    two-cell pacing, any future degenerate loop — all caught by the same
    "nothing novel is happening" test) costs at most the threshold instead
    of the whole episode budget. "auto" sizes it to
    max(256, episode_length // 16).
"""

import math

import numpy as np

from PoliwhiRL.checkpoints import (
    DERIVED_FLAG_TABLE,
    canonical_checkpoint,
    is_recordable_checkpoint,
)
from .goals import GoalsManager
from .visit_archive import VisitArchive, map_rung_id, trainer_rung_id
from .domain_reward_balancer import DomainRewardBalancer, discovery_domain
from .battle_ledger import BattleLedger
from .behaviour_tracker import BehaviourTracker

_VALID_BATTLE_TYPES = (0, 1, 2)
_VALID_PLAYER_STATES = (0, 1, 2, 4)
# Crystal has 26 map groups and no group holds more than ~100 maps; the key
# item pocket holds at most 25 entries. Reads outside these ranges are
# corrupted/garbage WRAM (observed 2026-10-25: seeded ep 1414 read map
# (15, 228) and key_items_count 255, and fired ~26 late-game flags in one
# step, paying 14k event + 6k key_item reward before the clip).
_MAX_MAP_BANK = 26
_MAX_MAP_NUM = 100
_MAX_KEY_ITEMS = 25
# Button -> RAM.get_player_direction() code (1=up, 2=down, 3=left, 4=right).
_BUTTON_DIRECTION = {"up": 1, "down": 2, "left": 3, "right": 4}


def is_ram_state_valid(env_vars):
    if int(env_vars.get("battle_type", 0)) not in _VALID_BATTLE_TYPES:
        return False
    if int(env_vars.get("player_state", 0)) not in _VALID_PLAYER_STATES:
        return False
    if (
        int(env_vars.get("X", 0)) == 0
        and int(env_vars.get("Y", 0)) == 0
        and int(env_vars.get("map_num", 0)) == 0
        and int(env_vars.get("map_bank", 0)) == 0
    ):
        return False
    if int(env_vars.get("map_bank", 0)) > _MAX_MAP_BANK:
        return False
    if int(env_vars.get("map_num", 0)) > _MAX_MAP_NUM:
        return False
    if int(env_vars.get("key_items_count", 0)) > _MAX_KEY_ITEMS:
        return False
    return True


class Rewards:
    def __init__(
        self, config, visit_archive=None, domain_balancer=None, battle_decay=None
    ):
        self.goals = GoalsManager(config)
        # The visit archive must outlive any individual Rewards instance
        # (env.reset() re-instantiates Rewards every episode). The owning
        # PyBoyEnvironment passes its archive in here; if no archive is
        # supplied — only happens in unit-test fixtures — we create a
        # private one whose counts will reset with this Rewards object.
        # Only the map-count side of the archive is used now (cell novelty
        # is per-episode — see module docstring), but it's still the right
        # place for the run-wide new-map ledger to live.
        self.visit_archive = (
            visit_archive if visit_archive is not None else VisitArchive()
        )
        # Cross-episode per-domain reward balancing (see
        # domain_reward_balancer.py) — opt-in, off unless the owning env
        # passes one in with domain_reward_balancing_enabled set. Falls back
        # to a private, per-episode (so effectively disabled) instance in
        # unit tests that construct Rewards directly.
        self.domain_balancer = (
            domain_balancer
            if domain_balancer is not None
            else DomainRewardBalancer(config)
        )

        self.max_steps = config["episode_length"]
        # When true, the episode ends the moment every configured goal has
        # fired (natural terminal, not a truncation). Off by default:
        # non-termination makes a milestone strictly additive ("reach goal
        # -> +reward AND keep exploring") rather than a trade-off against
        # the rest of the episode's reward, which is what stops the policy
        # from learning a goal and then abandoning it. Stage 1 (short,
        # simple) is the one place this is worth turning on.
        self.terminate_on_goal_complete = bool(
            config.get("terminate_on_goal_complete", False)
        )

        # ---- Milestone rewards (primary signal, always-on — see module docstring) ----
        self.flag_progress_reward = config.get("flag_progress_reward", 500)
        self.checkpoint_progress_reward = config.get(
            "checkpoint_progress_reward", self.flag_progress_reward
        )
        self.seeded_checkpoint_progress_reward = float(
            config.get("seeded_checkpoint_progress_reward", 10.0)
        )
        self.honest_checkpoint_reward_floor = float(
            config.get("honest_checkpoint_reward_floor", 0.1)
        )
        # Competence-gated checkpoint pricing (2026-10-25, opt-in). With it
        # on, a durable checkpoint's price is keyed to how RELIABLY honest
        # episodes reach it (the agent's rolling honest fire rate, broadcast
        # through the visit-archive replica), not to how OFTEN it has ever
        # fired. Count decay made the run's real gate (flag 31, 17% honest)
        # worth 40/sqrt(191) after 190 successes — the more it was learned the
        # less it paid, while it was still unreliable. Now it pays in full
        # until the honest rate passes checkpoint_competence_target, then
        # recedes linearly to the floor at 100%. Seeded reaches use the SAME
        # honest-competence price (a reverse-curriculum success on a weak rung
        # is exactly what should pay) — so seeded segment training is an
        # annuity only while the honest policy still can't do it.
        self.checkpoint_competence_gating = bool(
            config.get("checkpoint_competence_gating", False)
        )
        # Behind-start checkpoints (2026-12-07). {flag: rank}, the empirical
        # story order PPO.py builds from a source run's discovery log
        # (checkpoint_story_rank_from). A checkpoint flag that is unset at
        # episode start but ranks below the deepest ranked flag already set
        # is a skipped earlier beat (the post-Falkner save never got the
        # Route 30 berry): it pays nothing and is logged in
        # behind_flag_fire_step_log instead of flag_fire_step_log, so
        # competence and the reverse curriculum never target it. Without
        # this, honest post-Falkner episodes walked back to Route 30 for it.
        self.checkpoint_story_rank = {
            int(k): int(v)
            for k, v in (config.get("checkpoint_story_rank") or {}).items()
        }
        self._start_story_depth = None
        self.checkpoint_competence_target = float(
            config.get("checkpoint_competence_target", 0.6)
        )
        self.episode_seeded = bool(config.get("episode_seeded", False))
        # Story milestones (2026-10-29): named story beats priced above the
        # flat checkpoint_progress_reward. A flag milestone re-prices a
        # durable checkpoint flag; a map milestone pays the first entry into
        # that map per episode. Each pays independently and in any order, so
        # an optional one (a Pokémon Centre) can be skipped. The premium is
        # honest-only: seeded episodes keep the normal checkpoint price, so
        # segment practice from a snapshot can't farm it. Both stay
        # competence-gated, and a payout above reward_clip is carried into
        # the next steps instead of being clipped away.
        self._flag_milestone_price = {}
        self._map_milestone_price = {}
        self._trainer_milestone_price = {}
        for milestone in config.get("story_milestones", []) or []:
            price = float(milestone["reward"])
            if milestone["type"] == "flag":
                flag = int(milestone["flag_num"])
                if not is_recordable_checkpoint(flag):
                    raise ValueError(
                        f"story milestone flag {flag} is not a durable checkpoint "
                        "(PoliwhiRL/checkpoints.py DERIVED_FLAG_TABLE)"
                    )
                self._flag_milestone_price[flag] = price
            elif milestone["type"] == "map":
                key = (int(milestone["map_bank"]), int(milestone["map_num"]))
                self._map_milestone_price[key] = price
            elif milestone["type"] == "trainer":
                # First battle this episode against a trainer class (a gym
                # leader), won or lost; see _trainer_milestone_bonus.
                self._trainer_milestone_price[int(milestone["trainer_class"])] = price
            else:
                raise ValueError(
                    f"story milestone type must be flag, map or trainer: {milestone}"
                )
        self.map_goal_reward = config.get("map_goal_reward", 250)
        self.maps_visited_reward = config.get("maps_visited_reward", 0)
        self.pokedex_owned_reward = config.get("pokedex_owned_reward", 150)
        self.pokedex_seen_reward = config.get("pokedex_first_sight_reward", 10)
        self.key_item_pickup_reward = config.get("key_item_pickup_reward", 5)

        # ---- Battle progress (capped, decaying) ----
        self.battle_engagement_reward = config.get("battle_engagement_reward", 3.0)
        self.battle_win_reward = config.get("battle_win_reward", 8.0)
        self.battle_decay_coef = config.get("battle_decay_coef", 0.2)
        self.battle_reward_episode_cap = config.get("battle_reward_episode_cap", 30.0)
        # Trainer battles get their own independent per-episode pool so wild
        # grinding (cheap, abundant) can never saturate the budget a rarer,
        # harder trainer fight would otherwise earn from (or vice versa).
        # Defaults to battle_reward_episode_cap for stages that don't set it
        # explicitly, preserving today's magnitude per pool rather than
        # silently doubling total battle-reward headroom everywhere.
        self.trainer_battle_reward_episode_cap = config.get(
            "trainer_battle_reward_episode_cap", self.battle_reward_episode_cap
        )

        # ---- First trainer battle (big, checkpoint-style, uncapped) ----
        # Proxies the mandatory Route 29 rival fight via battle_type == 2
        # (see _battle_progress docstring) — a durable milestone bridging the
        # long gap between getting the Mystery Egg and delivering it to Elm.
        self.first_trainer_battle_reward = config.get(
            "first_trainer_battle_reward", 40.0
        )
        self.first_trainer_battle_seeded_reward = config.get(
            "first_trainer_battle_seeded_reward", 10.0
        )
        self.first_trainer_battle_honest_floor = config.get(
            "first_trainer_battle_honest_floor", 0.1
        )
        # Recurring premium (every trainer battle after the first, and the
        # first one too) on top of the generic engagement/win reward — see
        # _battle_progress. Widens the RELATIVE spread between trainer and
        # wild battles within the existing "battle" domain/cap/decay, rather
        # than raising the raw constant (which domain balancing's running-
        # mean normalization would otherwise absorb — see
        # domain_reward_balancer.py).
        self.trainer_battle_premium_multiplier = config.get(
            "trainer_battle_premium_multiplier", 2.5
        )

        # ---- First trainer battle WIN (rare, high-value; big uncapped,
        # checkpoint-style bonus) ----
        # Mirrors first_trainer_battle above exactly, but keyed to the
        # enemy_hp>0->0 KO rather than the battle_type 0->2 engagement
        # transition. A win is strictly rarer and more valuable than merely
        # entering a trainer battle, so it gets a slightly larger reward and
        # a slower honest decay floor — "make sure it's learnt" the moment it
        # happens, rather than relying on the capped/decayed battle_win_reward
        # (which exists purely to shape in-episode behaviour, not to make a
        # run-wide first-ever event maximally salient).
        self.first_trainer_battle_win_reward = config.get(
            "first_trainer_battle_win_reward", 50.0
        )
        self.first_trainer_battle_win_seeded_reward = config.get(
            "first_trainer_battle_win_seeded_reward", 15.0
        )
        self.first_trainer_battle_win_honest_floor = config.get(
            "first_trainer_battle_win_honest_floor", 0.15
        )

        # ---- Duplicate-species catches (capped, decaying; smaller than a
        # new-species catch) ----
        # pokedex_owned_reward (above) already pays big for a brand-NEW
        # species (pokedex_owned is a species-owned bitfield count, so it
        # can only increase on a genuinely new species — see RAM.py's
        # get_pokedex_owned). Catching a species already owned currently
        # pays nothing at all; this gives that a small, non-zero reward so
        # "catching is good" keeps reinforcing even once novelty runs out,
        # without competing with the big new-species signal. Gated to wild
        # encounters only (see _catch_progress) so starter/gift/egg pickups
        # (which also raise party_size) are never double-rewarded here.
        self.duplicate_catch_reward = config.get("duplicate_catch_reward", 20.0)
        self.catch_reward_episode_cap = config.get("catch_reward_episode_cap", 60.0)

        # ---- New-species catches (2026-10-25) ----
        # When on, a new species is paid at the moment a WILD catch is
        # confirmed (party grows during a wild battle whose owned-count rose
        # since the battle started — see _catch_progress), keyed on "the k-th
        # new species caught this episode" and depleted toward
        # species_catch_reward_floor. The old path paid on any pokedex_owned
        # rise, keyed on the absolute owned count — so starter evolution
        # (Cyndaquil -> Quilava at L14, no catch at all) "spent" the owned=2
        # threshold ~400 times and a real second-species catch then paid
        # 30/sqrt(400). With this on, _global_pokedex_bonus stops paying for
        # owned rises entirely (seen rises still pay).
        self.species_catch_reward_enabled = bool(
            config.get("species_catch_reward_enabled", False)
        )
        self.species_catch_reward = float(
            config.get("species_catch_reward", self.pokedex_owned_reward)
        )
        self.species_catch_reward_floor = float(
            config.get("species_catch_reward_floor", 0.34)
        )

        # ---- NPC / object interaction novelty (2026-10-25, opt-in) ----
        # Pays npc_talk_reward the first time per episode an A press from the
        # free-walking overworld STARTS a script aimed at a given (map,
        # faced tile) — talking to an NPC, a sign, a gym leader, a PC. Keyed
        # on the tile in front of the player, not (x, y, facing): the latter
        # paid the same sign/bookshelf once per approach tile and direction
        # (400-1000 "talks" an episode, the cap hit in New Bark). Depleted
        # run-wide via _milestone_refire_scale ("talk", key), so the Elm/Mom
        # conversations stop paying quickly while a new town's NPCs pay full.
        # Story gates (Elm, Mr. Pokemon, the catching tutor, gym leaders,
        # Sprout Tower elders) are all "go and talk to someone"; this rewards
        # the general skill without naming any target.
        self.npc_talk_reward = float(config.get("npc_talk_reward", 0.0))
        # The per-episode cap is a REWARD budget worth npc_talk_max_per_episode
        # full-value talks, not a count of talks: a count let the depleted
        # every-episode conversations (Mom, Elm, New Bark signs, each paying
        # ~0.05) use up all 15 slots before Cherrygrove, so a run-first talk
        # there (the Pokemon Center nurse) paid nothing (open_world_v2,
        # 2026-10-28).
        self.npc_talk_max_per_episode = int(config.get("npc_talk_max_per_episode", 40))
        self._talk_reward_paid_this_episode = 0.0
        self._prev_talk_context = None

        # ---- Progress keeps an episode alive (2026-10-25, opt-in) ----
        # The stagnation watchdog counts free-walking steps without a
        # first-this-episode cell. With lifelong coverage decay, a long walk
        # back over known ground to deliver a story item is genuinely
        # productive but cell-silent; any progress event (story flag, new map,
        # trainer win, new species, event-flag novelty, NPC talk) now resets
        # the counter too.
        self.stagnation_resets_on_progress = bool(
            config.get("stagnation_resets_on_progress", False)
        )

        # ---- Corruption guard (2026-10-25) ----
        # A frame that fails is_ram_state_valid pays nothing. A long STREAK
        # of them (the WRAM stayed garbage) or a burst of many curated story
        # flags flipping in one step ends the episode as "corrupt": no reward
        # that step, and vec_env drops its visits/milestones/captures so the
        # garbage never reaches the canonical archive or the snapshot pool.
        self.corrupt_invalid_streak = int(config.get("corrupt_invalid_streak", 64))
        self.corrupt_flag_burst = int(config.get("corrupt_flag_burst", 6))
        self._invalid_streak = 0
        self.corrupt = False

        # ---- Level-up ----
        self.level_up_reward = config.get("level_up_reward", 10)
        # ---- Party depth (v8, 2026-12-06; opt-in) ----
        # The level reward above is keyed on TOTAL party level, so levelling a
        # second Pokémon is worth no more than levelling the lead, and those
        # thresholds are crossed in almost every episode, so they have long
        # since decayed to ~5% of face value. Gym-leader battles are decided by
        # party depth: from just outside the Falkner battle, v7's
        # four-able-Pokémon start won 7/10 and its one-able start 2/8, with
        # the same lead level. This pays level thresholds of the 2nd..Kth
        # highest NON-EGG party levels separately, each keyed ("party_depth",
        # rank * 1000 + level) through _milestone_refire_scale (run-wide
        # decay, per-episode dedup). Raising a second Pokémon (switching it
        # in to share exp, or levelling a catch) reaches new thresholds and
        # pays near full price. Re-baselined across any party-size change,
        # so a catch, a deposit/withdraw or a faint-and-release never pays
        # by itself; the lead (rank 1) stays with the total-level channel.
        self.party_depth_level_reward = float(
            config.get("party_depth_level_reward", 0.0)
        )
        self.party_depth_ranks = int(config.get("party_depth_ranks", 3))
        self._prev_depth_levels = None

        # ---- Exploration (per-episode curiosity — see module docstring) ----
        # Per-episode first-visit coverage reward. Each cell pays
        # ``frontier_novelty_bonus`` the first time it is stepped onto THIS
        # episode (the per-episode gate below stops within-episode wiggling
        # from farming it). Optional provenance-specific cross-episode decay
        # makes a repeatedly covered route less valuable without allowing
        # seeded exploration to consume the honest policy's novelty signal.
        self.frontier_novelty_bonus = float(config.get("frontier_novelty_bonus", 1.0))
        # First entry to a new map (and, bigger, a whole new BANK/region —
        # e.g. crossing Route 29 -> Cherrygrove) this episode. Flat and
        # episodic. new_bank_reward dwarfs a home re-sweep's marginal value
        # so pushing into genuinely new territory always beats re-covering
        # the known region.
        self.new_map_reward = float(config.get("new_map_reward", 5.0))
        self.new_bank_reward = float(config.get("new_bank_reward", 20.0))
        # First entry this episode into a map that is a reverse-curriculum
        # frontier rung (a map seeded play reaches but honest play rarely
        # does — see VecPPOAgent._frontier_rungs). Priced like a durable
        # checkpoint under competence gating, so it fades as the honest rate
        # rises and the map stops being a target. 0 disables.
        self.frontier_rung_entry_reward = float(
            config.get("frontier_rung_entry_reward", 0.0)
        )
        # OPTIONAL NGU-style lifelong term (default OFF — the one place that
        # uses training-wide global knowledge). When enabled, the per-cell
        # coverage payout decays toward a configurable floor as completed
        # episodes of the same provenance (honest or seeded) reach the cell.
        self.frontier_lifelong_decay = bool(
            config.get("frontier_lifelong_decay", False)
        )
        self.frontier_lifelong_decay_floor = max(
            0.0,
            min(1.0, float(config.get("frontier_lifelong_decay_floor", 0.0))),
        )
        # OPTIONAL NGU-style lifelong term for the MAP/BANK reward (default
        # OFF). The same novelty principle as frontier_lifelong_decay, one
        # level up: when enabled, new_map/new_bank payouts are multiplied by
        # 1/sqrt(1 + run-wide entry count), so re-entering a map the run has
        # toured thousands of times pays ~0 and only genuinely-new regions pay
        # full. Kills the "tour the known building cluster every episode for a
        # flat map bonus" local optimum without teaching a route — it is
        # reward-shaping only (never in the observation), so the policy still
        # sees purely egocentric/per-episode state.
        self.map_lifelong_decay = bool(config.get("map_lifelong_decay", False))
        # ---- Revisit re-reward on story progress ----
        # A story beat (any OBSERVABLE derived-table flag flip — the same
        # flags the policy sees in its RAM vector) genuinely changes the world:
        # a route opens, an NPC needs re-visiting. When that happens the whole
        # explored region stops being "done" and backtracking through it should
        # pay again — otherwise the return leg to the professor is a dead,
        # gradient-less corridor. On a flag flip we re-open coverage
        # (_novel_cells_this_episode is cleared) so cells can pay once more,
        # but a cell the agent has ALREADY visited this episode re-pays at
        # ``revisit_novelty_scale`` of full while genuinely-new-this-episode
        # ground still pays full. The strict ordering new(1.0) > revisit(scale)
        # > nothing(0) keeps the frontier gradient dominant — backtracking is
        # rewarded without out-bidding real exploration, and because the flag
        # bit is in the observation the policy can learn "something changed ->
        # re-explore". 0 disables the re-reward (a flip then only re-opens
        # full-price on truly-new ground).
        self.revisit_novelty_scale = float(config.get("revisit_novelty_scale", 0.5))
        self.flag_reopens_novelty = bool(config.get("flag_reopens_novelty", True))
        # The reopen scale itself depletes within an episode (2026-10-25
        # fix): the first flag-triggered reopen pays revisit_novelty_scale in
        # full, but with ~4-5 curated flags firing per honest episode (the
        # same early-game handful, since the save-state is fixed), an
        # undecaying reopen let the whole known cell loop be fully re-swept
        # several times per episode for a flat 0.85x annuity that only grew
        # as the archive grew — live data showed frontier_revisit_cells
        # climbing 14x over ~1000 episodes while frontier_new_cells (actual
        # coverage) had already plateaued. Depleting the reopen itself with
        # the same 1/sqrt(1+n) idiom used everywhere else in this file
        # (_milestone_refire_scale) makes each additional re-sweep within one
        # episode pay less, without touching the per-episode new-cell payout
        # (frontier_novelty_bonus) or the cross-episode archive at all.
        self._current_revisit_scale = self.revisit_novelty_scale
        # ---- Menu / UI-state novelty (behavioural exploration) ----
        # Coverage novelty over the discrete UI/menu context, not just the map
        # cell: pays ``menu_novelty_bonus`` the first time each distinct
        # (battle_type, ui_byte, map_handler_byte) tuple is reached this
        # episode (revisit-discounted and flag-re-opened exactly like tiles).
        # A saturated "always attack" battle policy has no reason to open the
        # BAG and find the ball; making unseen menu contexts intrinsically
        # worth reaching pulls it to explore the menu tree, where the pokedex/
        # party payoff for actually catching then takes over. General across
        # every menu (bag, party-switch, item) — not a hardcoded "throw ball"
        # reward. 0 disables. Bounded per episode (finite distinct contexts,
        # each pays once per epoch), so it cannot be farmed.
        self.menu_novelty_bonus = float(config.get("menu_novelty_bonus", 0.0))
        # ---- Event-flag novelty (the interaction/story-gate drive, OFF by
        # default). The curated milestone reward above only pays for the ~48
        # flags a human hand-listed in gym_env._DERIVED_FLAG_TABLE; the dense
        # INTERMEDIATE event flags Crystal sets for small interactions (talked
        # to NPC, received item, script step reached) pay nothing and give no
        # gradient toward the interactions that cross a story gate. When
        # enabled, this pays event_novelty_bonus for the first 0->1 flip THIS
        # episode of ANY bit in the whole wEventFlags region (0xDA72-0xDB71),
        # depleted by 1/sqrt(1 + run-wide fire count) so a genuinely-new
        # interaction pays full while a bit that flips every episode (clock /
        # sprite-visibility churn — the noisy-TV failure mode) is depleted to
        # ~0 within a handful of episodes. Area-invariant and hand-authors no
        # golden path — it just rewards "make the world change in a way it
        # hasn't before". Off by default because a few flag regions are
        # non-monotonic; exclude the documented-bad bits (26 transient,
        # 1726 sprite-visibility) and any others via event_novelty_exclude_flags.
        self.event_novelty_enabled = bool(config.get("event_novelty_enabled", False))
        self.event_novelty_bonus = float(config.get("event_novelty_bonus", 2.0))
        # Every curated DERIVED_FLAG_TABLE flag is ALSO always excluded here
        # (2026-10-25 fix), not just the two non-monotonic bits above: those
        # ~49 flags already pay in full through _global_flag_progress_bonus
        # (flag/checkpoint domain), so without this a curated flag's 0->1
        # transition was being paid twice through two independent,
        # independently-depleting channels. event_novelty is meant to cover
        # the dense, UNcurated intermediate flags the milestone table doesn't
        # reach — this makes that disjointness actually hold.
        # Flags 0-7 (EVENT_TEMPORARY_UNTIL_MAP_RELOAD_1..8) are scratch bits the
        # game clears on every map load, so they are always excluded too: one
        # fired on the Players-house stairs and paid event +10 (2026-10-28).
        self._event_novelty_exclude = (
            set(int(f) for f in config.get("event_novelty_exclude_flags", [26, 1726]))
            | {int(flag_num) for flag_num, _name in DERIVED_FLAG_TABLE}
            | set(range(8))
        )
        # Track which event-flag bits fire each step whenever EITHER the
        # event-novelty reward OR flag-state Go-Explore capture needs it
        # (gym_env reads _last_step_event_fires to snapshot "verge of the next
        # event" states). Decoupled from the reward so capture works even if
        # the reward weight is 0.
        self._track_event_fires = self.event_novelty_enabled or bool(
            config.get("goexplore_flag_capture", False)
        )
        # [(bit, run_wide_fire_count), ...] fired THIS step (see
        # _detect_event_fires). Cleared every step in calculate_reward.
        self._last_step_event_fires = []

        self.whiteout_penalty = config.get("whiteout_penalty", -100)

        # ---- Potential-based shaping (Ng et al. 1999) ----
        # F = gamma * Phi(s') - Phi(s) with gamma = potential_shaping_gamma,
        # default ppo_gamma. Shaping is policy-invariant only when its gamma
        # is the learner's discount AND the absorbing state has Phi = 0 (Ng
        # et al. 1999); a zero-bootstrap terminal therefore refunds
        # gamma * Phi(s_T) (see _terminal_potential_refund). The undiscounted
        # sum "leaks" (1 - gamma) * Phi per step, but PPO optimises the
        # discounted return, where that leak is exactly what cancels out.
        # The previous default of 1.0 under a 0.999 PPO gamma was the
        # non-invariant form: it paid ~(1 - gamma) * Phi per step for
        # standing next to the nearest frontier cell, reachable or not, and
        # in open_world_v5 that was the only non-zero reward in stagnation
        # tails (Route 32 push-back gate, Ruins chambers).
        # Run-frontier potential: Phi = c * (1 - min(d, H) / H), d = path
        # distance to the nearest run-frontier cell (env-computed, see
        # PyBoyEnvironment._run_frontier). Phi is held at its last value when
        # d is unavailable (indoors with no frontier, scripts), so entering a
        # building is neutral rather than a fall to zero.
        # Resource potential: Phi = c * (party HP frac + party PP frac) / 2.
        # Healing at a Pokémon Center pays what the fight cost, getting
        # depleted costs it; a deplete/heal loop nets zero, so it rewards
        # staying battle-ready, never grinding heals.
        self._potential_gamma = float(
            config.get("potential_shaping_gamma", config.get("ppo_gamma", 1.0))
        )
        self.run_frontier_potential_coef = float(
            config.get("run_frontier_potential_coef", 0.0)
        )
        self.run_frontier_horizon = float(
            config.get("run_frontier_potential_horizon", 256)
        )
        self.resource_potential_coef = float(config.get("resource_potential_coef", 0.0))
        self._prev_frontier_potential = None
        self._prev_resource_potential = None
        # Applied every valid step. Small and negative — time pressure, not
        # a dominant term.
        self.step_penalty = float(config.get("step_penalty", -0.02))

        # ---- Stagnation truncation (see module docstring) ----
        # Consecutive free-walking steps without a first-this-episode cell
        # before the episode is truncated. "auto" scales with the episode
        # budget; 0 / None disables. Scripted frames and battles freeze the
        # counter (position is stale / legitimately fixed there) so a long
        # cutscene or fight can never false-trigger it.
        raw_stagnation = config.get("stagnation_truncation_steps", "auto")
        if raw_stagnation == "auto":
            self._stagnation_limit = max(256, int(self.max_steps) // 16)
        else:
            self._stagnation_limit = int(raw_stagnation or 0)
        self._stagnation_steps = 0

        # ---- Battle-progress watchdog (see calculate_reward) ----
        # The free-walking stagnation counter above deliberately FREEZES
        # during battle (battle_type != 0) so a genuine multi-turn fight is
        # never truncated mid-swing. The unintended consequence: a battle
        # that stops making progress — PP exhausted, an unwinnable/looping
        # move-menu, the "mash A on a depleted move" attractor — has NO
        # ceiling short of the whole episode budget (observed in
        # 00_freeform_gamearea_xlong3 ep_3404: 36,202 consecutive battle
        # steps, 88% of the episode, ~98% of presses the A button). This is
        # a battle-specific analogue: it counts consecutive battle steps with
        # NO change in enemy HP ratio or party HP (the two ground-truth
        # signals that a turn actually resolved), and terminates with a zero
        # bootstrap once the threshold is crossed. Any real turn — dealing OR
        # taking damage —
        # resets it, so a long but progressing fight is safe; only a battle
        # that is genuinely going nowhere is cut.
        #
        # The policy sees battle state and the stagnation clock, so ordinary
        # policy exploration remains the primary escape route. This cap only
        # prevents a pathological env from polluting a rollout with tens of
        # thousands of identical dead transitions. It is deliberately loose
        # enough to permit recovery and repetition of the escape before the
        # budget is reallocated. Truncation only fires when escape did not
        # happen, so it never erases an earlier successful transition from the
        # buffer. "auto" matches the free-walking stagnation scale
        # (episode_length // 16, floor 512); 0 / None disables.
        raw_battle_stag = config.get("battle_stagnation_truncation_steps", "auto")
        if raw_battle_stag == "auto":
            self._battle_stagnation_limit = max(512, int(self.max_steps) // 16)
        else:
            self._battle_stagnation_limit = int(raw_battle_stag or 0)
        self._battle_stagnation_steps = 0
        self._prev_battle_enemy_hp = None
        self._prev_battle_party_hp = None

        # Battle-flee reward REMOVED: rewarding a successful escape from a
        # wild battle was easy, farmable income that taught permanent battle
        # avoidance (never builds a party — bites at the rival/gyms). Wild
        # battles are handled purely by the battle-stagnation watchdog above.

        self.clip = config.get("reward_clip", 1000)

        # Optional rounding of the reward delivered to PPO. This changes the
        # training objective; use ``None`` when sub-cent components such as a
        # -0.005 step cost must be preserved. Default 2 for legacy stages.
        self.reward_round_dp = config.get("reward_round_dp", 2)

        # Per-episode novelty / progress trackers.
        self._novel_cells_this_episode = set()
        # True per-episode visit history (never cleared until episode end),
        # separate from _novel_cells_this_episode which is the "paid at the
        # current reward epoch" gate that a flag flip re-opens. Determines
        # whether a re-paid cell is a revisit (discounted) vs genuinely new,
        # and backs the honest visited-mask / frontier-direction observation
        # features so they stay monotonic across a flag re-open.
        self._ever_visited_cells_this_episode = set()
        # Menu/UI-state novelty (see _menu_novelty_bonus): paid-this-epoch gate
        # and true-history set, mirroring the cell sets above.
        self._novel_menu_states_this_episode = set()
        self._ever_menu_states_this_episode = set()
        # Genuinely-novel-this-episode cell keys, queued by
        # _frontier_novelty_bonus and reported via terminal_info at episode
        # end so the agent can merge them into the persistent (run-wide)
        # VisitArchive — this is what backs global_rarity_coef and the
        # matching RAM observation feature with real cross-episode data.
        self._cells_to_record = set()
        self._maps_to_record = set()
        # RAM-vector history features (see gym_env._build_ram_vector): let
        # the POLICY see its own exploration frontier directly, not just
        # feel it via reward.
        self._steps_since_novel_cell = 0
        self._last_cell_novel = False
        self._flag_reopens_this_episode = 0
        # Diagnostic: the step number at which each goal rung fired this episode.
        self.goal_fire_steps = []
        self._prev_rung = 0
        self.explored_tiles = set()
        # Per-episode. Cross-episode map novelty lives in visit_archive.
        self.explored_maps = set()
        # Per-episode maps / banks (regions) whose new_map / new_bank bonus has
        # been paid (or deliberately waived). Separate from explored_maps so a
        # map first entered during a script pays once the script ends.
        self._new_map_paid = set()
        self.explored_banks = set()

        # Diagnostic-only, run-wide discovery log: one record per genuine
        # first-ever (this whole run, not just this episode) milestone
        # fire — {"type": "flag"|"map"|"pokedex_seen"|"pokedex_owned"|
        # "level"|"key_item", "key": <flag_num / (bank,num) / species-delta
        # / level-delta>, "step": step within this episode}. Reported via
        # terminal_info (like reward_breakdown) and stamped with the
        # episode index by the agent when merged — see
        # VecPPOAgent._commit_episode. Purely additive: never read by
        # reward/observation code, exists only so a discovery-order graph
        # (which milestone became reachable, and when, relative to others)
        # can be reconstructed after a run instead of hand-authored.
        self._discoveries_this_episode = []
        # This episode's pending milestone state, reported via
        # terminal_info and merged into visit_archive's run-wide ledger at
        # episode end (see get_milestone_state) — what makes the discovery
        # log above actually correct (run-wide first-ever, not per-episode
        # first-ever) for milestone types with no persistent in-game state.
        self._flags_fired_pending = set()
        # (kind, key) milestone events fired this episode, merged into the
        # archive's fire-count table at episode end. Backs the re-fire
        # decay in _milestone_refire_scale.
        self._milestone_fires_pending = set()
        self._checkpoint_fires_pending = set()
        # (kind, key) milestone thresholds already PAID this episode — the
        # within-episode dedup that stops a non-monotonic counter (or a farm
        # loop) from re-paying the same threshold every up-tick. See
        # _milestone_refire_scale.
        self._milestone_thresholds_paid = set()
        # Event-flag novelty per-episode state (see _event_novelty_bonus):
        # snapshot of the wEventFlags bytes at episode start, the set of bits
        # already paid this episode, and the pending set of bits fired this
        # episode (merged into the archive's run-wide fire-count ledger).
        self._event_flags_initial = None
        self._event_flags_fired = set()
        self._event_flags_fired_pending = set()
        self._episode_max_pokedex_seen = 0
        self._episode_max_pokedex_owned = 0
        self._episode_max_level = 0
        self._episode_max_key_items = 0
        # Diagnostic-only, per-episode: [flag_num, step] for EVERY derived-
        # table flag fire this episode, unconditioned on any stage's goal
        # list. goal_fire_steps above only covers configured goals, so a
        # goal-less (freeform) stage would otherwise have no time-to-rung
        # series at all — and time-to-rung vs episode budget is the trigger
        # metric for reviving snapshot seeding.
        self.flag_fire_step_log = []
        self.behind_flag_fire_step_log = []
        # Same, for map and trainer story milestones: [rung id, step] per
        # first fire this episode (see visit_archive map_rung_id /
        # trainer_rung_id). Backs first-honest recordings and the report.
        self.milestone_fire_step_log = []

        # Per-source reward accumulators for diagnostic logging.
        self._episode_breakdown = {
            "flag": 0.0,
            "checkpoint_honest": 0.0,
            "checkpoint_seeded": 0.0,
            "map_goal": 0.0,
            "maps_visited": 0.0,
            "pokedex": 0.0,
            "key_item": 0.0,
            "battle": 0.0,
            "first_trainer_battle": 0.0,
            "first_trainer_battle_win": 0.0,
            "catch": 0.0,
            "level": 0.0,
            "party_depth": 0.0,
            "frontier": 0.0,
            "menu": 0.0,
            "new_map": 0.0,
            "map_rung": 0.0,
            "event": 0.0,
            "talk": 0.0,
            "step_penalty": 0.0,
            "whiteout": 0.0,
            "frontier_potential": 0.0,
            "resource_potential": 0.0,
            "rounding_adjustment": 0.0,
            "clip_adjustment": 0.0,
            "delivery_cast_adjustment": 0.0,
            "delivered_total": 0.0,
            # Accounting-only: scaled_total - raw_total from domain
            # balancing (see domain_reward_balancer.py), so delivered_total
            # still reconciles against the sum of raw per-source values.
            # Zero whenever domain_reward_balancing_enabled is off.
            "domain_scale_adjustment": 0.0,
        }

        # Always-on global-progress trackers (see module docstring). Baseline
        # is seeded on first call each episode, not hardcoded to 0/empty, so
        # a save-state that starts mid-progress doesn't get re-paid for
        # already-true state.
        self._flag_table_initial = None
        self._start_story_depth = None
        self._flag_table_fired = {}
        self._last_checkpoint_progress_reward = 0.0
        self._last_step_checkpoint_fires = []
        self._last_step_milestone_fires = []
        self._prev_pokedex_seen = None
        self._prev_pokedex_owned = None
        self._prev_level_party_size = None
        self._prev_level_total = None
        self._prev_key_items_count = None

        # Ordered list of unique (map_bank, map_num) pairs entered during
        # the training portion of this episode.
        self._recent_maps_n = int(config.get("ram_recent_maps_n", 6))
        self._recent_maps_list = []

        self.done = False
        self.truncated = False
        # Which cut-off ended the episode: None (natural terminal / still
        # running), "budget" (time-limit — bootstraps), or "stagnation" /
        # "battle_stagnation" (stuck — zero-bootstrap terminal). Only "budget"
        # is bootstrapped in the GAE (see vec_env / _per_env_gae).
        self.truncation_cause = None
        self.last_action = None
        self.steps = 0
        self.cumulative_reward = 0

        # Whiteout gating.
        self._prev_party_size = None
        self._prev_party_hp = None
        self._whiteout_armed_map = None
        self._whiteout_this_step = False
        self.whiteouts = 0
        self._reset_episode_diagnostics()
        self._milestone_start_map = None
        self._trainer_battle_open = False
        self._milestone_payout_this_step = 0.0
        self._clip_carry = 0.0

        # Battle-progress trackers.
        self._prev_battle_type = None
        self._prev_enemy_hp = None
        # The battle engagement/win DECAY counters are RUN-WIDE, not per-episode:
        # env.reset() recreates this Rewards every episode, so counters owned
        # here were wiped each episode and the same already-solved trainer
        # battles on the same map re-paid up to the 100/episode trainer cap
        # forever (post_falkner_v8: 6 identical trainer battles every episode,
        # ~82 battle reward/ep, 60.6% of last-quarter honest reward while
        # honest coverage collapsed). The owning PyBoyEnvironment passes a
        # dict it keeps across resets, like visit_archive; unit tests that
        # construct Rewards directly fall back to a private dict.
        self._battle_decay = (
            battle_decay if battle_decay is not None else {"engaged": {}, "won": {}}
        )
        self._battle_engaged_maps = self._battle_decay["engaged"]
        self._battle_won_maps = self._battle_decay["won"]
        self._battle_reward_paid_wild = 0.0
        self._battle_reward_paid_trainer = 0.0
        self._first_trainer_battle_fired_this_episode = False
        self._first_trainer_battle_pending = False
        self._first_trainer_win_fired_this_episode = False
        self._first_trainer_win_pending = False

        # Catch-progress trackers (separate from _prev_party_size above,
        # which is whiteout-gating state with different reset semantics).
        # _prev_catch_battle_type is its own copy of the previous step's
        # battle_type -- NOT shared with _battle_progress's _prev_battle_type,
        # which _battle_progress overwrites to the *current* step's value
        # before _catch_progress runs each step (see calculate_reward's call
        # order), which would make a "previous step" check against it always
        # collapse to the current-step check.
        self._prev_catch_party_size = None
        self._prev_catch_pokedex_owned = None
        self._prev_catch_battle_type = None
        self._catch_reward_paid = 0.0
        self._catch_decay_maps = {}
        self._pending_catch = None

        # Discrete per-episode event counts — diagnostic/plotting only,
        # never read by the reward path itself. See get_episode_event_counts.
        self._episode_trainer_wins = 0
        self._episode_catches = 0
        self._episode_new_species_catches = 0
        self._episode_duplicate_catches = 0
        # Frontier new-vs-revisit split — diagnostic only. `frontier` is the
        # dominant honest reward source in every mature run; without this the
        # dollar amount the discounted-revisit path (`revisit_novelty_scale`,
        # re-opened by `flag_reopens_novelty`) contributes is unmeasurable.
        self._episode_frontier_new_cells = 0
        self._episode_frontier_revisit_cells = 0
        self._episode_frontier_new_reward = 0.0
        self._episode_frontier_revisit_reward = 0.0
        # Owned-count snapshot taken when the current wild battle began (see
        # _catch_progress) — None outside a wild battle.
        self._catch_battle_owned_start = None
        self._episode_talks = 0

    # ------------------------------------------------------------------ #
    # Properties (delegate to GoalsManager)                               #
    # ------------------------------------------------------------------ #

    @property
    def N_goals(self):
        return self.goals.N_goals

    @N_goals.setter
    def N_goals(self, value):
        self.goals.N_goals = value

    @property
    def flag_goals_completed(self):
        return self.goals.flag_goals_completed

    @property
    def map_goals_completed(self):
        return self.goals.map_goals_completed

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def start_new_episode(self):
        self._prev_frontier_potential = None
        self._prev_resource_potential = None
        self.done = False
        self.truncated = False
        self.truncation_cause = None
        self.last_action = None
        self.steps = 0
        self.cumulative_reward = 0
        self._prev_party_size = None
        self._prev_party_hp = None
        self._whiteout_armed_map = None
        self._whiteout_this_step = False
        self.whiteouts = 0
        self._reset_episode_diagnostics()
        self._milestone_start_map = None
        self._trainer_battle_open = False
        self._milestone_payout_this_step = 0.0
        self._clip_carry = 0.0
        self._novel_cells_this_episode = set()
        self._ever_visited_cells_this_episode = set()
        self._novel_menu_states_this_episode = set()
        self._ever_menu_states_this_episode = set()
        self._cells_to_record = set()
        self._maps_to_record = set()
        self._steps_since_novel_cell = 0
        self._last_cell_novel = False
        self._flag_reopens_this_episode = 0
        self._current_revisit_scale = self.revisit_novelty_scale
        self._stagnation_steps = 0
        self._battle_stagnation_steps = 0
        self._prev_battle_enemy_hp = None
        self._prev_battle_party_hp = None
        self.goal_fire_steps = []
        self._prev_rung = 0
        self.explored_maps = set()
        self._new_map_paid = set()
        self.explored_banks = set()
        self._recent_maps_list = []
        self._discoveries_this_episode = []
        self._flags_fired_pending = set()
        self._milestone_fires_pending = set()
        self._checkpoint_fires_pending = set()
        self._milestone_thresholds_paid = set()
        self._event_flags_initial = None
        self._event_flags_fired = set()
        self._event_flags_fired_pending = set()
        self._last_step_event_fires = []
        self._last_step_checkpoint_fires = []
        self._last_step_milestone_fires = []
        self._episode_max_pokedex_seen = 0
        self._episode_max_pokedex_owned = 0
        self._episode_max_level = 0
        self._episode_max_key_items = 0
        self.flag_fire_step_log = []
        self.behind_flag_fire_step_log = []
        self.milestone_fire_step_log = []
        for key in self._episode_breakdown:
            self._episode_breakdown[key] = 0.0
        self._prev_battle_type = None
        self._prev_enemy_hp = None
        # Battle engagement/win DECAY counters are deliberately NOT reset here:
        # every episode resets to the same save, so a per-episode reset made the
        # same already-solved trainer battles pay full (up to the 100/episode
        # trainer cap) again every episode. post_falkner_v8's last-quarter
        # honest reward was 60.6% battle (many episodes at the 100.18 cap)
        # while honest coverage collapsed. Keeping the decay run-wide (still
        # keyed by (map, battle_type)) means only genuinely new fights pay
        # near-full. The per-episode paid caps below still bound each episode.
        self._battle_reward_paid_wild = 0.0
        self._battle_reward_paid_trainer = 0.0
        self._first_trainer_battle_fired_this_episode = False
        self._first_trainer_battle_pending = False
        self._first_trainer_win_fired_this_episode = False
        self._first_trainer_win_pending = False
        self._prev_catch_party_size = None
        self._prev_catch_pokedex_owned = None
        self._prev_catch_battle_type = None
        self._catch_reward_paid = 0.0
        self._catch_decay_maps = {}
        self._pending_catch = None
        self._episode_trainer_wins = 0
        self._episode_catches = 0
        self._episode_new_species_catches = 0
        self._episode_duplicate_catches = 0
        self._episode_frontier_new_cells = 0
        self._episode_frontier_revisit_cells = 0
        self._episode_frontier_new_reward = 0.0
        self._episode_frontier_revisit_reward = 0.0
        self._catch_battle_owned_start = None
        self._episode_talks = 0
        self._talk_reward_paid_this_episode = 0.0
        self._prev_talk_context = None
        self._invalid_streak = 0
        self.corrupt = False
        self._flag_table_initial = None
        self._start_story_depth = None
        self._flag_table_fired = {}
        self._prev_pokedex_seen = None
        self._prev_pokedex_owned = None
        self._prev_level_party_size = None
        self._prev_depth_levels = None
        self._prev_level_total = None
        self._prev_key_items_count = None
        self.goals.reset_episode_trackers()

    def seed_explored_maps(self, map_keys):
        """Pre-fill the per-episode ``explored_maps`` set with maps the
        action-replay walked through. Called by ``PyBoyEnvironment.replay_actions``
        after ``start_new_episode`` so the training segment's first step on
        an already-seen map doesn't fire a spurious new_map bonus."""
        for key in map_keys:
            map_key = (int(key[0]), int(key[1]))
            self.explored_maps.add(map_key)
            self._new_map_paid.add(map_key)
            self.explored_banks.add(map_key[0])

    def get_episode_breakdown(self):
        """Per-source reward totals for the current episode."""
        return dict(self._episode_breakdown)

    def get_discoveries(self):
        """This episode's genuine run-wide first-ever milestone fires (see
        _discoveries_this_episode). Diagnostic only."""
        return list(self._discoveries_this_episode)

    def progressed_domains(self):
        """Which skill domains (see domain_reward_balancer.py) produced
        genuinely new progress this episode. Diagnostic only since the
        balancer's progress-activity multiplier was removed 2026-10-23; the
        attribution logic is kept as the spec for any future discovery-grade
        progress proxy. "frontier"/"milestone" use the run-wide first-ever
        discovery log; "battle" has no discovery type of its own (no run-wide
        "first catch" entry exists) so it uses a weaker per-episode proxy:
        did any battle reward fire at all. Call once, at episode end, before
        this Rewards instance is discarded."""
        domains = set()
        for d in self._discoveries_this_episode:
            domain = discovery_domain(d.get("type"))
            if domain:
                domains.add(domain)
        if self._episode_breakdown.get("battle", 0.0) != 0.0:
            domains.add("battle")
        return domains

    def get_milestone_state(self):
        """This episode's pending milestone state, for the agent to merge
        into visit_archive's run-wide ledger (see VisitArchive.merge_milestones).
        The maxima/flags back the discovery log; ``milestone_fires`` backs
        the re-fire depletion the reward path reads
        (see _milestone_refire_scale)."""
        return {
            "flags_fired": sorted(self._flags_fired_pending),
            "pokedex_seen_max": self._episode_max_pokedex_seen,
            "pokedex_owned_max": self._episode_max_pokedex_owned,
            "level_max": self._episode_max_level,
            "key_items_max": self._episode_max_key_items,
            "milestone_fires": sorted(self._milestone_fires_pending),
            # Event-flag bits that fired 0->1 this episode over the whole
            # wEventFlags region — merged into the archive's run-wide
            # fire-count ledger that backs the event-novelty decay.
            "event_flags_fired": sorted(self._event_flags_fired_pending),
            "checkpoint_fires": sorted(self._checkpoint_fires_pending),
            "first_trainer_battle_fired": self._first_trainer_battle_pending,
            "first_trainer_battle_win_fired": self._first_trainer_win_pending,
        }

    def get_episode_event_counts(self):
        """Discrete per-episode counts for rare/interesting events —
        diagnostic/plotting only, never read by the reward path itself (the
        reward path reads the uncapped first-ever bonuses' own pending
        state instead, see get_milestone_state). Lets training_metrics.json
        show "how many trainer wins / catches this episode" directly,
        rather than only the dollar reward those events paid."""
        return {
            "trainer_wins": self._episode_trainer_wins,
            "npc_talks": self._episode_talks,
            "catches": self._episode_catches,
            "new_species_catches": self._episode_new_species_catches,
            "duplicate_catches": self._episode_duplicate_catches,
            "frontier_new_cells": self._episode_frontier_new_cells,
            "frontier_revisit_cells": self._episode_frontier_revisit_cells,
            "frontier_new_reward": self._episode_frontier_new_reward,
            "frontier_revisit_reward": self._episode_frontier_revisit_reward,
            "whiteouts": self.whiteouts,
            "heals": self._episode_heals,
            "wall_bumps": self._episode_wall_bumps,
            "walk_presses": self._episode_walk_presses,
            "lead_level_gains": self._episode_lead_level_gains,
            "nonlead_level_gains": self._episode_nonlead_level_gains,
            "top3_levels": list(self._episode_top3_levels),
            "battles": self._battle_ledger.export(),
            "behaviour": {
                **self._behaviour.export(),
                # [flag, step] of checkpoint fires that were behind the
                # episode's start (unpaid; see checkpoint_story_rank).
                "behind_flag_fire_steps": [
                    list(e) for e in self.behind_flag_fire_step_log
                ],
            },
        }

    def _reset_episode_diagnostics(self):
        if getattr(self, "_battle_ledger", None) is None:
            self._battle_ledger = BattleLedger()
        self._battle_ledger.reset()
        if getattr(self, "_behaviour", None) is None:
            self._behaviour = BehaviourTracker()
        self._behaviour.reset()
        self._episode_heals = 0
        self._episode_wall_bumps = 0
        self._episode_walk_presses = 0
        self._episode_lead_level_gains = 0
        self._episode_nonlead_level_gains = 0
        self._episode_top3_levels = []
        self._prev_resources_full = None
        self._prev_diag_party_size = None
        self._prev_party_levels = None
        self._prev_walk_state = None

    # ------------------------------------------------------------------ #
    # Main reward calculation                                             #
    # ------------------------------------------------------------------ #

    def calculate_reward(self, env_vars, button_press):
        self.steps += 1
        # Only holds THIS step's event-flag fires; invalid frames report none.
        self._last_step_event_fires = []
        self._last_step_checkpoint_fires = []
        self._last_step_milestone_fires = []

        valid = is_ram_state_valid(env_vars)
        self._invalid_streak = 0 if valid else self._invalid_streak + 1
        if valid and self._flag_burst_detected(env_vars["story_flags"]):
            self.corrupt = True

        if valid and not self.corrupt:
            maps_before = len(self.explored_maps)
            wins_before = self._episode_trainer_wins
            species_before = self._episode_new_species_catches
            mb, mn = int(env_vars["map_bank"]), int(env_vars["map_num"])
            self.goals.note_map_visit(mb, mn)

            # GoalsManager calls below still run for their side effects on
            # this STAGE's configured goal counters (termination via
            # all_goal_thresholds_met, success-rate metrics) — their return
            # values no longer drive reward directly (see module docstring).
            # map_fires is the one exception: reaching a specific configured
            # coordinate has no general substitute, so it still pays here.
            maps_visited_fires = self.goals.check_maps_visited_goals()
            map_fires = self.goals.check_map_goals(mb, mn)
            self.goals.check_flag_goals(env_vars["story_flags"])
            self.goals.check_trainer_goals(
                env_vars.get("battle_type", 0), env_vars.get("other_trainer_class", 0)
            )
            party_size, party_level, _party_hp, party_exp = env_vars["party_info"]
            self.goals.check_pokedex_goals(
                env_vars["pokedex_seen"], env_vars["pokedex_owned"]
            )
            self.goals.check_level_goals(party_size, party_level)

            r_map_goal = map_fires * self.map_goal_reward
            r_maps_visited = maps_visited_fires * self.maps_visited_reward
            r_flag = self._global_flag_progress_bonus(env_vars["story_flags"])
            r_checkpoint = self._last_checkpoint_progress_reward
            r_map_milestone = self._map_milestone_bonus(env_vars)
            r_map_milestone += self._trainer_milestone_bonus(env_vars)
            r_flag += r_map_milestone
            r_checkpoint += r_map_milestone
            self._milestone_payout_this_step = r_checkpoint
            r_pokedex = self._global_pokedex_bonus(
                env_vars["pokedex_seen"], env_vars["pokedex_owned"]
            )
            r_level = self._global_level_bonus(party_size, party_level)
            r_depth = self._party_depth_bonus(env_vars)
            r_key_item = self._global_key_item_bonus(env_vars.get("key_items_count", 0))

            r_battle, r_first_trainer_battle, r_first_trainer_win = (
                self._battle_progress(env_vars)
            )
            r_catch = self._catch_progress(env_vars)
            maps_known = len(self.explored_maps)
            r_map = self._new_map_bonus(env_vars)
            r_rung = (
                self._frontier_rung_entry_bonus(env_vars)
                if len(self.explored_maps) > maps_known
                else 0.0
            )
            r_front = self._frontier_novelty_bonus(env_vars)
            r_menu = self._menu_novelty_bonus(env_vars)
            if self._track_event_fires:
                self._last_step_event_fires = self._detect_event_fires(
                    env_vars["story_flags"]
                )
            r_event = self._event_novelty_bonus()
            r_talk = self._npc_talk_bonus(env_vars, button_press)
            r_wo = self._check_whiteout(env_vars)
            r_fpot = self._frontier_potential_shaping(env_vars)
            r_rpot = self._resource_potential_shaping(env_vars)
            self._track_episode_diagnostics(env_vars, button_press)
            self._battle_ledger.observe(env_vars, self._episode_catches)
            self._behaviour.observe(
                env_vars,
                whiteout=bool(self._whiteout_this_step),
                catches=self._episode_catches,
                heals=self._episode_heals,
            )
            progressed = (
                r_flag > 0
                or r_event > 0
                or r_talk > 0
                or len(self.explored_maps) > maps_before
                or self._episode_trainer_wins > wins_before
                or self._episode_new_species_catches > species_before
            )

            self._episode_breakdown["flag"] += r_flag - r_checkpoint
            checkpoint_key = (
                "checkpoint_seeded" if self.episode_seeded else "checkpoint_honest"
            )
            self._episode_breakdown[checkpoint_key] += r_checkpoint
            self._episode_breakdown["map_goal"] += r_map_goal
            self._episode_breakdown["maps_visited"] += r_maps_visited
            self._episode_breakdown["pokedex"] += r_pokedex
            self._episode_breakdown["key_item"] += r_key_item
            self._episode_breakdown["level"] += r_level
            self._episode_breakdown["party_depth"] += r_depth
            self._episode_breakdown["battle"] += r_battle
            self._episode_breakdown["first_trainer_battle"] += r_first_trainer_battle
            self._episode_breakdown["first_trainer_battle_win"] += r_first_trainer_win
            self._episode_breakdown["catch"] += r_catch
            self._episode_breakdown["new_map"] += r_map
            self._episode_breakdown["map_rung"] += r_rung
            self._episode_breakdown["frontier"] += r_front
            self._episode_breakdown["menu"] += r_menu
            self._episode_breakdown["event"] += r_event
            self._episode_breakdown["talk"] += r_talk
            self._episode_breakdown["whiteout"] += r_wo
            self._episode_breakdown["frontier_potential"] += r_fpot
            self._episode_breakdown["resource_potential"] += r_rpot
            self._episode_breakdown["step_penalty"] += self.step_penalty

            # Domain balancing (see domain_reward_balancer.py, opt-in via
            # domain_reward_balancing_enabled): group into skill domains and
            # equalise typical fire magnitude BEFORE summing, so a milestone
            # fire can't drown out a frontier fire (or vice versa) purely by
            # raw size. A no-op (returns the raw value unchanged) when
            # disabled, so `total` is identical to the old flat sum by
            # default. whiteout and step_penalty are direct penalties, not
            # domain-scaled (see domain_reward_balancer.py). Event-flag
            # novelty is its OWN domain (2026-10-23): sharing milestone's
            # running mean let a 10.0 event bonus inflate that mean and
            # shrink every story source's effective weight ~10x, the exact
            # in-domain coupling the module docstring warns about.
            frontier_raw = r_front + r_map + r_menu
            battle_raw = r_battle + r_first_trainer_win
            milestone_raw = (
                r_flag
                + r_map_goal
                + r_maps_visited
                + r_key_item
                + r_level
                + r_depth
                + r_first_trainer_battle
                + r_talk
                + r_rung
            )
            catching_raw = r_pokedex + r_catch
            event_raw = r_event
            frontier_scaled = self.domain_balancer.scale("frontier", frontier_raw)
            battle_scaled = self.domain_balancer.scale("battle", battle_raw)
            milestone_scaled = self.domain_balancer.scale("milestone", milestone_raw)
            catching_scaled = self.domain_balancer.scale("catching", catching_raw)
            event_scaled = self.domain_balancer.scale("event", event_raw)
            self._episode_breakdown["domain_scale_adjustment"] += (
                (frontier_scaled - frontier_raw)
                + (battle_scaled - battle_raw)
                + (milestone_scaled - milestone_raw)
                + (catching_scaled - catching_raw)
                + (event_scaled - event_raw)
            )

            total = (
                frontier_scaled
                + battle_scaled
                + milestone_scaled
                + catching_scaled
                + event_scaled
                + r_wo
                + r_fpot
                + r_rpot
                + self.step_penalty
            )

            # Log the step at which each goal rung fired (diagnostic;
            # covers every configured goal type — pokédex/level rungs were
            # previously missed, so e.g. a "get starter" goal never logged
            # a fire step).
            rung = (
                self.n_map_goals_completed()
                + self.n_flag_goals_completed()
                + self.goals.trainer_goals_completed
                + self.n_pokedex_goals_completed()
                + self.n_level_goals_completed()
            )
            if rung > self._prev_rung:
                self.goal_fire_steps.extend(
                    [int(self.steps)] * (rung - self._prev_rung)
                )
                self._prev_rung = rung

            if self.terminate_on_goal_complete and self.goals.all_goal_thresholds_met():
                self.done = True

            # Stagnation accounting: every non-battle step counts toward the
            # truncation threshold; battles have their own watchdog below.
            # Scripted overlays count too (2026-10-28): with settle stepping
            # a text box or menu action is one step, so no story scene comes
            # near the threshold, while a policy that opens START and idles
            # in its menus (no action mask any more) must still time out.
            # A novel cell resets the counter only while walking — during a
            # script the position, and _last_cell_novel, are stale.
            # _last_cell_novel is maintained by _frontier_novelty_bonus
            # every valid step, independent of the bonus being enabled.
            if self.stagnation_resets_on_progress and progressed:
                self._stagnation_steps = 0
            elif int(env_vars.get("battle_type", 0)) == 0:
                if self._last_cell_novel and not env_vars.get("script_active", False):
                    self._stagnation_steps = 0
                else:
                    self._stagnation_steps += 1

            # Battle-progress watchdog accounting (see __init__). Runs on the
            # battle steps the free-walking counter above deliberately skips.
            # A turn that actually resolves changes either enemy HP (we dealt
            # damage / it fainted) or party HP (we took damage) — either
            # resets the counter. Consecutive battle steps that move neither
            # are the stuck signature. Outside battle the counter and its
            # baselines are cleared so the next fight starts fresh.
            if int(env_vars.get("battle_type", 0)) != 0:
                cur_enemy_hp = int(env_vars.get("enemy_hp", 0))
                cur_party_hp = int(env_vars["party_info"][2])
                progressed = (
                    self._prev_battle_enemy_hp is None
                    or cur_enemy_hp != self._prev_battle_enemy_hp
                    or cur_party_hp != self._prev_battle_party_hp
                )
                if progressed:
                    self._battle_stagnation_steps = 0
                else:
                    self._battle_stagnation_steps += 1
                self._prev_battle_enemy_hp = cur_enemy_hp
                self._prev_battle_party_hp = cur_party_hp
            else:
                self._battle_stagnation_steps = 0
                self._prev_battle_enemy_hp = None
                self._prev_battle_party_hp = None
        else:
            total = 0.0

        self.last_action = button_press

        if self.steps > self.max_steps:
            # Budget cut-off: a genuine time-limit truncation. The episode was
            # still making progress and merely ran out of clock, so the value
            # SHOULD bootstrap the (unobserved) continuation. truncation_cause
            # == "budget" is the only cause the agent bootstraps on (see
            # vec_env terminal_info / _per_env_gae).
            self.done = True
            self.truncated = True
            self.truncation_cause = "budget"

        if (
            self._stagnation_limit > 0
            and self._stagnation_steps >= self._stagnation_limit
        ):
            # Stagnation cut-off: the episode has gone a full threshold of
            # free-walking steps without touching a single new-this-episode
            # cell — it is absorbed in a loop (wall, pacing, or otherwise) or
            # has exhausted its reachable region. This is NOT bootstrapped: it
            # is treated as a zero-bootstrap terminal (truncation_cause is
            # "stagnation", which the agent excludes from the GAE bootstrap
            # mask). Rationale: bootstrapping here made the critic value the
            # stuck state at ~V(post-reset) — a fresh, novelty-rich episode —
            # so being absorbed in a dead pocket looked like a cheap route to
            # a high-value reset, and there was zero advantage to leaving.
            # Cutting the bootstrap gives the stuck region a low (near-zero)
            # value, so escaping it finally has positive advantage.
            self.done = True
            self.truncated = True
            # Do not overwrite a budget cause set the same step (budget wins;
            # it is the honest continuation semantics).
            if self.truncation_cause is None:
                self.truncation_cause = "stagnation"

        if (
            self._battle_stagnation_limit > 0
            and self._battle_stagnation_steps >= self._battle_stagnation_limit
        ):
            # Battle-progress cut-off: a full threshold of consecutive battle
            # steps with no change in enemy or party HP — the fight is stuck
            # (see __init__). Like the free-walking stagnation cut-off above
            # this is a zero-bootstrap terminal (truncation_cause
            # "battle_stagnation"), NOT a bootstrapped time-limit: a fight
            # going nowhere should not inherit the value of the fresh episode
            # that follows the reset. This is the backstop for the "36k steps
            # mashing A in one unwinnable battle" failure; the stuck-
            # temperature mechanism is what should break most stalls first.
            self.done = True
            self.truncated = True
            if self.truncation_cause is None:
                self.truncation_cause = "battle_stagnation"

        if self.corrupt or (
            self.corrupt_invalid_streak > 0
            and self._invalid_streak >= self.corrupt_invalid_streak
        ):
            # Zero-bootstrap terminal; vec_env strips the episode's archive /
            # milestone / capture payload so garbage WRAM never propagates.
            self.corrupt = True
            self.done = True
            self.truncated = True
            self.truncation_cause = "corrupt"

        if self.done and self.truncation_cause != "budget":
            # Every cause but "budget" is a zero-bootstrap terminal.
            total += self._terminal_potential_refund()

        raw_total = float(total)
        rounded_total = raw_total
        if self.reward_round_dp is not None:
            rounded_total = round(raw_total, int(self.reward_round_dp))
        # Milestone value the clip cut off on earlier steps is delivered now,
        # so a story milestone priced above reward_clip keeps its value. Only
        # checkpoint/milestone payouts carry: anything else over the clip
        # (e.g. a garbage-RAM spike) is still cut.
        carry_in = self._clip_carry
        self._clip_carry = 0.0
        clipped_total = float(np.clip(rounded_total + carry_in, -self.clip, self.clip))
        excess = rounded_total + carry_in - clipped_total
        if excess > 0:
            self._clip_carry = min(
                excess, carry_in + max(0.0, self._milestone_payout_this_step)
            )
        self._milestone_payout_this_step = 0.0
        delivered = np.float32(clipped_total)

        self._episode_breakdown["rounding_adjustment"] += rounded_total - raw_total
        self._episode_breakdown["clip_adjustment"] += clipped_total - rounded_total
        self._episode_breakdown["delivery_cast_adjustment"] += (
            float(delivered) - clipped_total
        )
        self._episode_breakdown["delivered_total"] += float(delivered)
        self.cumulative_reward += float(delivered)
        return delivered, self.done

    # ------------------------------------------------------------------ #
    # Reward subroutines                                                  #
    # ------------------------------------------------------------------ #

    def _shape(self, phi, prev):
        """gamma * phi - prev, or 0 on the first observation of the episode."""
        if prev is None:
            return 0.0
        return self._potential_gamma * phi - prev

    def _terminal_potential_refund(self):
        """-gamma * Phi(s_T) for each potential, paid once on a terminal the
        agent does not bootstrap: the absorbing state has Phi = 0, so the
        final transition is 0 - Phi(s_{T-1}) rather than the
        gamma * Phi(s_T) - Phi(s_{T-1}) already paid this step. Without it
        an episode cut off beside high potential keeps that potential as
        reward."""
        refund = 0.0
        for attr, key in (
            ("_prev_frontier_potential", "frontier_potential"),
            ("_prev_resource_potential", "resource_potential"),
        ):
            phi = getattr(self, attr)
            if phi:
                r = -self._potential_gamma * phi
                self._episode_breakdown[key] += r
                refund += r
            setattr(self, attr, None)
        return refund

    def _frontier_potential_shaping(self, env_vars):
        if not self.run_frontier_potential_coef:
            return 0.0
        d = env_vars.get("run_frontier_distance")
        prev = self._prev_frontier_potential
        if d is None:
            if prev is None:
                return 0.0
            phi = prev
        else:
            frac = min(float(d), self.run_frontier_horizon) / self.run_frontier_horizon
            phi = self.run_frontier_potential_coef * (1.0 - frac)
        self._prev_frontier_potential = phi
        return self._shape(phi, prev)

    def _resource_potential_shaping(self, env_vars):
        if not self.resource_potential_coef:
            return 0.0
        res = env_vars.get("party_resources")
        if not res:
            return 0.0
        phi = self.resource_potential_coef * 0.5 * (float(res[0]) + float(res[1]))
        prev = self._prev_resource_potential
        self._prev_resource_potential = phi
        # A whiteout heals the party on the warp home. Re-baseline instead of
        # paying that heal back, so the potential lost while fainting stands
        # as its cost and only a real heal (nurse, Mom) earns +dphi. Also
        # held while a whiteout is pending, in case the heal lands a step
        # before the warp; losses still pay, including the final hit.
        if self._whiteout_this_step:
            return 0.0
        shaped = self._shape(phi, prev)
        if self._whiteout_armed_map is not None:
            return min(0.0, shaped)
        return shaped

    def _check_whiteout(self, env_vars):
        """One-shot whiteout penalty, paid on the warp that ends it.

        The all-fainted step (party HP 0) arms it and the next step that
        has party HP back on a DIFFERENT map confirms it. The faint itself
        lands under a battle script, so a check gated on ``script_active``
        never saw it (bugs_found.md, 2026-10-29); requiring the warp keeps a
        transient 0-HP read at battle start, which recovers on the same
        map, from firing. Closes the "free Pokémon Center teleport"
        loophole."""
        self._whiteout_this_step = False
        party_size, _, party_hp, _ = env_vars["party_info"]
        if party_size <= 0:
            return 0
        # Reset on party-size change (catching/joining a Pokémon changes
        # total HP without anyone taking damage).
        if self._prev_party_size is not None and party_size != self._prev_party_size:
            self._prev_party_size = party_size
            self._prev_party_hp = party_hp
            self._whiteout_armed_map = None
            return 0
        self._prev_party_size = party_size
        self._prev_party_hp = party_hp
        map_key = (int(env_vars["map_bank"]), int(env_vars["map_num"]))
        if party_hp == 0:
            if self._whiteout_armed_map is None:
                self._whiteout_armed_map = map_key
            return 0
        armed = self._whiteout_armed_map
        if armed is None:
            return 0
        if map_key != armed:
            self._whiteout_armed_map = None
            self._whiteout_this_step = True
            self.whiteouts += 1
            return self.whiteout_penalty
        if not env_vars.get("script_active", False):
            # HP back on the same map outside a script: not a whiteout.
            self._whiteout_armed_map = None
        return 0

    def _track_episode_diagnostics(self, env_vars, button_press):
        """Per-episode counters for the health report: non-whiteout heals,
        wall bumps and lead / non-lead level gains. Never read by the reward
        path."""
        res = env_vars.get("party_resources")
        party_size = int(env_vars["party_info"][0])
        if res and party_size > 0:
            full = float(res[0]) >= 0.999 and float(res[1]) >= 0.999
            if (
                full
                and self._prev_resources_full is False
                and party_size == self._prev_diag_party_size
                and not self._whiteout_this_step
                and self._whiteout_armed_map is None
            ):
                self._episode_heals += 1
            self._prev_resources_full = full
        else:
            self._prev_resources_full = None

        levels = tuple(env_vars.get("party_levels") or ())
        prev_levels = self._prev_party_levels
        if prev_levels is not None and len(levels) == len(prev_levels) == party_size:
            deltas = [cur - old for cur, old in zip(levels, prev_levels)]
            # A party reorder moves levels between slots and shows a drop
            # somewhere; only all-non-negative changes are level-ups.
            if deltas and min(deltas) >= 0:
                self._episode_lead_level_gains += deltas[0]
                self._episode_nonlead_level_gains += sum(deltas[1:])
        self._prev_party_levels = levels
        self._prev_diag_party_size = party_size
        if levels:
            self._episode_top3_levels = sorted(levels, reverse=True)[:3]

        # Wall bump: a free-walking press in the direction already faced
        # that leaves the player on the same tile (a press in a new
        # direction only turns).
        walk = (
            int(env_vars["map_bank"]),
            int(env_vars["map_num"]),
            int(env_vars["X"]),
            int(env_vars["Y"]),
            int(env_vars.get("player_direction", 0)),
        )
        free = not env_vars.get("script_active", False) and not int(
            env_vars.get("battle_type", 0)
        )
        prev = self._prev_walk_state
        if free and prev is not None:
            pressed = _BUTTON_DIRECTION.get(button_press)
            if pressed and pressed == prev[4] and walk[:4] == prev[:4]:
                self._episode_wall_bumps += 1
            if pressed:
                self._episode_walk_presses += 1
        self._prev_walk_state = walk if free else None

    def _milestone_refire_scale(self, kind, key):
        """Depletion factor for a milestone re-fire:
        ``1 / sqrt(1 + prior_episode_fire_count)`` from the run-wide
        archive — the same rule that gates cell/frontier income. A run-first
        fire pays in full; an every-episode re-fire decays toward zero but
        never fully dark (the corridor stays anchored, it just stops paying
        full rent). Without this, the first milestone on the corridor is a
        full-price annuity every episode and becomes a stable farming
        equilibrium that outbids all exploration (observed 2026-07-11).
        Replica staleness is bounded by one rollout, same as cells — worst
        case a genuinely-first fire pays full on a couple of parallel envs.

        Within a single episode, each ``(kind, key)`` milestone threshold pays
        at most ONCE. A monotonic counter crosses each threshold exactly once,
        so this is a no-op for well-behaved progress. A *re-cross* means the
        underlying count wobbled down and back up — a non-monotonic RAM read,
        an item tossed and re-picked-up, a menu-reorder, or an outright farm
        loop. Without this guard the threshold-crossing loops
        (``_global_key_item_bonus`` / ``_global_pokedex_bonus`` /
        ``_global_level_bonus``) re-paid the same threshold every up-tick,
        while the run-wide depletion above could never catch up: the
        ``_milestone_fires_pending`` set records only ONE fire per episode no
        matter how many times it re-crossed, so ``n`` grew ~1/episode while the
        farm paid thousands of times at that same barely-depleted scale.
        Observed 2026-07-20: ``key_items_count`` oscillation drove the
        ``key_item`` source to ~17k/episode and collapsed exploration (honest
        unique_maps 16 -> 5.6). Deduping per episode aligns payment with the
        ledger (one fire == one pending entry == +1 archive count).
        """
        mkey = (str(kind), int(key))
        if mkey in self._milestone_thresholds_paid:
            return 0.0
        self._milestone_thresholds_paid.add(mkey)
        n = self.visit_archive.milestone_fire_count(kind, key)
        self._milestone_fires_pending.add(mkey)
        return 1.0 / math.sqrt(1.0 + n)

    def _checkpoint_progress_bonus(self, flag_num):
        """Provenance-aware durable-checkpoint reward.

        Honest reaches decay only with prior honest reaches and retain a small
        anchor. Seeded reaches have a lower independently-depleting budget, so
        downstream segment training cannot become a permanent annuity or erase
        the incentive to consolidate the checkpoint from the canonical start.
        """
        mkey = ("checkpoint", int(flag_num))
        if mkey in self._milestone_thresholds_paid:
            return 0.0
        self._milestone_thresholds_paid.add(mkey)
        n = self.visit_archive.checkpoint_fire_count(
            flag_num, seeded=self.episode_seeded
        )
        self._checkpoint_fires_pending.add(int(flag_num))
        price = float(self.checkpoint_progress_reward)
        if not self.episode_seeded:
            price = self._flag_milestone_price.get(int(flag_num), price)
        if self.checkpoint_competence_gating:
            return price * self.competence_scale(flag_num)
        if self.episode_seeded:
            return self.seeded_checkpoint_progress_reward / math.sqrt(1.0 + n)
        scale = max(
            self.honest_checkpoint_reward_floor,
            1.0 / math.sqrt(1.0 + n),
        )
        return price * scale

    def _map_milestone_bonus(self, env_vars):
        """First entry this episode into a configured map milestone. The
        map the episode starts on never pays (a snapshot may start inside
        one). Honest entries pay the milestone price, competence-gated on
        the map's honest entry rate; seeded entries pay the seeded checkpoint
        price, depleting with seeded reaches, because a seeded episode can
        start just past a milestone and walk back into it."""
        if not self._map_milestone_price:
            return 0.0
        key = (int(env_vars["map_bank"]), int(env_vars["map_num"]))
        if self._milestone_start_map is None:
            self._milestone_start_map = key
        price = self._map_milestone_price.get(key)
        if price is None or key == self._milestone_start_map:
            return 0.0
        rung = map_rung_id(*key)
        mkey = ("checkpoint", rung)
        if mkey in self._milestone_thresholds_paid:
            return 0.0
        self._milestone_thresholds_paid.add(mkey)
        self._checkpoint_fires_pending.add(rung)
        self.milestone_fire_step_log.append([rung, int(self.steps)])
        if self.episode_seeded:
            n = self.visit_archive.checkpoint_fire_count(rung, seeded=True)
            return self.seeded_checkpoint_progress_reward / math.sqrt(1.0 + n)
        if self.checkpoint_competence_gating:
            return price * self.competence_scale(rung)
        n = self.visit_archive.checkpoint_fire_count(rung, seeded=False)
        return price * max(
            self.honest_checkpoint_reward_floor, 1.0 / math.sqrt(1.0 + n)
        )

    def _trainer_milestone_bonus(self, env_vars):
        """First battle this episode against a configured trainer class (a
        gym leader), won or lost: reaching and engaging the leader is the
        rung before the badge. Detected on the battle_type 0 -> 2 opening
        (``_prev_battle_type`` is still last step's value here, since
        _battle_progress runs later in the step), and on the following
        battle steps in case the class byte lands a step after the mode
        byte. A battle already running at episode start never pays. Not
        competence-gated (no honest rate is kept for trainer rungs): it
        depletes with run-wide reaches like an ungated checkpoint, and
        seeded reaches pay the seeded checkpoint price."""
        if not self._trainer_milestone_price:
            return 0.0
        cur_bt = int(env_vars.get("battle_type", 0))
        if cur_bt != 2:
            self._trainer_battle_open = False
            return 0.0
        if self._prev_battle_type == 0:
            self._trainer_battle_open = True
        if not getattr(self, "_trainer_battle_open", False):
            return 0.0
        cls = int(env_vars.get("other_trainer_class", 0))
        price = self._trainer_milestone_price.get(cls)
        if price is None:
            return 0.0
        rung = trainer_rung_id(cls)
        mkey = ("checkpoint", rung)
        if mkey in self._milestone_thresholds_paid:
            return 0.0
        self._milestone_thresholds_paid.add(mkey)
        self._checkpoint_fires_pending.add(rung)
        self.milestone_fire_step_log.append([rung, int(self.steps)])
        self._last_step_milestone_fires.append(rung)
        n = self.visit_archive.checkpoint_fire_count(rung, seeded=self.episode_seeded)
        if self.episode_seeded:
            return self.seeded_checkpoint_progress_reward / math.sqrt(1.0 + n)
        return price * max(
            self.honest_checkpoint_reward_floor, 1.0 / math.sqrt(1.0 + n)
        )

    def competence_scale(self, flag_num):
        """Price multiplier for a durable checkpoint under competence gating:
        1.0 while the rolling honest fire rate is at or below
        checkpoint_competence_target, falling linearly to
        honest_checkpoint_reward_floor at a 100% honest rate. A checkpoint
        the honest policy has never reached reads as rate 0 (full price)."""
        rate = self.visit_archive.checkpoint_competence(canonical_checkpoint(flag_num))
        target = min(max(self.checkpoint_competence_target, 0.0), 0.999)
        scale = (1.0 - rate) / (1.0 - target)
        return max(self.honest_checkpoint_reward_floor, min(1.0, scale))

    def _flag_burst_detected(self, story_flags):
        """True when more than ``corrupt_flag_burst`` curated story flags
        would flip 0->1 on this single step — no legitimate script sets that
        many derived-table flags at once; a garbage WRAM read does. Also
        seeds the flag-table baseline on the first call (same as
        _global_flag_progress_bonus)."""
        if self.corrupt_flag_burst <= 0:
            return False
        if self._flag_table_initial is None:
            self._seed_flag_baseline(story_flags)
            return False
        fresh = 0
        for flag_num, _name in DERIVED_FLAG_TABLE:
            if self._flag_table_fired.get(flag_num, False):
                continue
            byte_idx, bit_idx = flag_num // 8, flag_num % 8
            now_bit = (story_flags[byte_idx] >> bit_idx) & 1
            start_bit = (self._flag_table_initial[byte_idx] >> bit_idx) & 1
            if now_bit == 1 and start_bit == 0:
                fresh += 1
        return fresh > self.corrupt_flag_burst

    def _npc_talk_bonus(self, env_vars, button_press):
        """See npc_talk_reward in __init__. The context is the PREVIOUS
        step's free-walking position/facing; an interaction is that step
        followed by an A press that leaves a script running."""
        context = None
        if not env_vars.get("script_active", False) and (
            int(env_vars.get("battle_type", 0)) == 0
        ):
            context = (
                int(env_vars["map_bank"]),
                int(env_vars["map_num"]),
                int(env_vars["X"]),
                int(env_vars["Y"]),
                int(env_vars.get("player_direction", 0)),
            )
        prev = self._prev_talk_context
        self._prev_talk_context = context
        if (
            prev is None
            or button_press != "a"
            or not env_vars.get("script_active", False)
            or int(env_vars.get("battle_type", 0)) != 0
        ):
            return 0.0
        self._episode_talks += 1
        budget = self.npc_talk_reward * self.npc_talk_max_per_episode
        if self.npc_talk_reward <= 0 or self._talk_reward_paid_this_episode >= budget:
            return 0.0
        bank, num, x, y, facing = prev
        # Project direction convention: 1=up, 2=down, 3=left, 4=right.
        dx, dy = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}.get(facing, (0, 0))
        tx, ty = (x + dx) & 0xFF, (y + dy) & 0xFF
        key = ((bank * 256 + num) * 256 + tx) * 256 + ty
        scale = self._milestone_refire_scale("talk", key)
        if scale <= 0:
            return 0.0
        paid = min(
            self.npc_talk_reward * scale, budget - self._talk_reward_paid_this_episode
        )
        self._talk_reward_paid_this_episode += paid
        return paid

    def _seed_flag_baseline(self, story_flags):
        """Snapshot the episode-start flag bytes (whichever caller sees the
        flags first: the burst detector runs before the progress bonus) and
        the start's story depth for _is_behind_start."""
        self._flag_table_initial = bytes(story_flags)
        self._start_story_depth = max(
            (
                rank
                for flag, rank in self.checkpoint_story_rank.items()
                if (self._flag_table_initial[flag // 8] >> (flag % 8)) & 1
            ),
            default=-1,
        )

    def _is_behind_start(self, flag_num):
        """A checkpoint first reached (in the source run) before the deepest
        flag this episode started with: see checkpoint_story_rank."""
        rank = self.checkpoint_story_rank.get(int(flag_num))
        return (
            rank is not None
            and self._start_story_depth is not None
            and rank < self._start_story_depth
            and is_recordable_checkpoint(flag_num)
        )

    def _global_flag_progress_bonus(self, story_flags):
        """Pays ``flag_progress_reward`` (scaled by the re-fire depletion,
        see ``_milestone_refire_scale``) for ANY fresh 0->1 transition among
        ALL flags in ``gym_env._DERIVED_FLAG_TABLE`` — not just ones a stage
        config names (see module docstring). Snapshots the initial
        flag-bytes on first call so flags already true at episode start
        (e.g. earlier-game story state baked into the save-state) don't fire.

        Lazy import: gym_env imports Rewards at module scope, so importing
        gym_env back at module scope here would be circular. By the time
        this method actually runs, gym_env is already fully loaded.
        """
        if self._flag_table_initial is None:
            self._seed_flag_baseline(story_flags)

        total = 0.0
        self._last_checkpoint_progress_reward = 0.0
        for flag_num, _name in DERIVED_FLAG_TABLE:
            if self._flag_table_fired.get(flag_num, False):
                continue
            byte_idx, bit_idx = flag_num // 8, flag_num % 8
            now_bit = (story_flags[byte_idx] >> bit_idx) & 1
            start_bit = (self._flag_table_initial[byte_idx] >> bit_idx) & 1
            if now_bit == 1 and start_bit == 0:
                self._flag_table_fired[flag_num] = True
                if self._is_behind_start(flag_num):
                    self.behind_flag_fire_step_log.append(
                        [int(flag_num), int(self.steps)]
                    )
                    continue
                if is_recordable_checkpoint(flag_num):
                    paid = self._checkpoint_progress_bonus(flag_num)
                    self._last_step_checkpoint_fires.append(int(flag_num))
                else:
                    paid = self.flag_progress_reward * self._milestone_refire_scale(
                        "flag", flag_num
                    )
                total += paid
                if is_recordable_checkpoint(flag_num):
                    self._last_checkpoint_progress_reward += paid
                self._flags_fired_pending.add(int(flag_num))
                self.flag_fire_step_log.append([int(flag_num), int(self.steps)])
                # Story beat -> the world changed. Re-open coverage / menu
                # novelty so backtracking through already-explored ground pays
                # again (discounted for revisits, full for genuinely-new
                # ground — see _frontier_novelty_bonus / _menu_novelty_bonus).
                # The _ever_* history sets are intentionally NOT cleared, so
                # revisits stay identifiable and the observation features stay
                # monotonic. Clearing is idempotent across multiple flags in
                # one step.
                if self.flag_reopens_novelty:
                    # The reopen's own revisit price depletes with each
                    # additional reopen THIS episode (first reopen pays
                    # revisit_novelty_scale in full; each subsequent one
                    # pays less) — see the note on _current_revisit_scale
                    # above for why.
                    self._current_revisit_scale = (
                        self.revisit_novelty_scale
                        / math.sqrt(1.0 + self._flag_reopens_this_episode)
                    )
                    self._flag_reopens_this_episode += 1
                    self._novel_cells_this_episode.clear()
                    self._novel_menu_states_this_episode.clear()
                # Reward-calc's own tracker above resets every episode by
                # design (flags re-fire every episode — no snapshot
                # seeding). The discovery log wants run-wide first-ever
                # instead, which only visit_archive (persistent across
                # episodes) can answer — its replica is at most one
                # rollout stale, same bound as new_map's global_count.
                if not self.visit_archive.flag_ever_fired(flag_num):
                    self._discoveries_this_episode.append(
                        {"type": "flag", "key": int(flag_num), "step": int(self.steps)}
                    )
        return total

    def _global_pokedex_bonus(self, pokedex_seen, pokedex_owned):
        """Pays for ANY new pokedex species (seen/owned), not just when a
        stage configures a pokedex goal. Baseline seeded on first call this
        episode (not hardcoded 0) so a mid-progress save-state isn't re-paid."""
        if self._prev_pokedex_seen is None:
            self._prev_pokedex_seen = int(pokedex_seen)
            self._prev_pokedex_owned = int(pokedex_owned)
            return 0.0
        prev_seen, prev_owned = self._prev_pokedex_seen, self._prev_pokedex_owned
        seen_delta = max(0, int(pokedex_seen) - prev_seen)
        owned_delta = max(0, int(pokedex_owned) - prev_owned)
        self._prev_pokedex_seen = int(pokedex_seen)
        self._prev_pokedex_owned = int(pokedex_owned)
        # Pay per count-threshold crossed, each depleted by how many prior
        # EPISODES already reached that threshold (keyed on the absolute
        # count, not the species — every episode restarts from the same
        # save-state, so "owned reached 1 again" is the re-fire being farmed,
        # while "owned reached 2 for the first time this run" pays in full).
        reward = 0.0
        for t in range(prev_seen + 1, int(pokedex_seen) + 1):
            reward += self.pokedex_seen_reward * self._milestone_refire_scale(
                "pokedex_seen", t
            )
        # Owned rises are paid by _catch_progress (per confirmed wild catch)
        # when species_catch_reward_enabled — an owned rise is otherwise just
        # as likely to be an evolution as a catch.
        if not self.species_catch_reward_enabled:
            for t in range(prev_owned + 1, int(pokedex_owned) + 1):
                reward += self.pokedex_owned_reward * self._milestone_refire_scale(
                    "pokedex_owned", t
                )
        # Discovery log wants "has ANY prior episode ever reached this many"
        # (run-wide, via visit_archive), not "did this episode's count just
        # increase" — every episode's counts start from 0 and climb the
        # same way, so a within-episode delta alone would (mis-)fire every
        # episode. "key" is the new absolute count reached, not the delta.
        if seen_delta and int(pokedex_seen) > self.visit_archive.pokedex_seen_max():
            self._discoveries_this_episode.append(
                {
                    "type": "pokedex_seen",
                    "key": int(pokedex_seen),
                    "step": int(self.steps),
                }
            )
        if owned_delta and int(pokedex_owned) > self.visit_archive.pokedex_owned_max():
            self._discoveries_this_episode.append(
                {
                    "type": "pokedex_owned",
                    "key": int(pokedex_owned),
                    "step": int(self.steps),
                }
            )
        self._episode_max_pokedex_seen = max(
            self._episode_max_pokedex_seen, int(pokedex_seen)
        )
        self._episode_max_pokedex_owned = max(
            self._episode_max_pokedex_owned, int(pokedex_owned)
        )
        return reward

    def _global_level_bonus(self, party_size, party_level):
        """Pays per total party level gained, always — not gated behind a
        configured `level` goal. Suppressed across a party-size change
        (catching/joining a Pokémon changes total level without anyone
        actually leveling up)."""
        if self._prev_level_party_size is None:
            self._prev_level_party_size = party_size
            self._prev_level_total = party_level
            return 0.0
        if party_size != self._prev_level_party_size:
            # Register a party-size milestone on GROWTH (caught / received a
            # Pokemon) so the Go-Explore "caught" capture (gym_env) can rank
            # post-catch snapshots by run-wide rarity — same milestone ledger
            # the reward decay uses. Registration only; pays no reward here
            # (rewarding party growth directly would be farmable via
            # catch/release). A shrink (whiteout, release) registers nothing.
            if party_size > self._prev_level_party_size:
                self._milestone_fires_pending.add(("party_size", int(party_size)))
            self._prev_level_party_size = party_size
            self._prev_level_total = party_level
            return 0.0
        prev_total = self._prev_level_total
        gained = max(0, party_level - prev_total)
        self._prev_level_total = party_level
        if gained and party_level > self.visit_archive.level_max():
            self._discoveries_this_episode.append(
                {"type": "level", "key": int(party_level), "step": int(self.steps)}
            )
        self._episode_max_level = max(self._episode_max_level, int(party_level))
        # Per total-level threshold, depleted by prior-episode re-fires
        # (see _milestone_refire_scale) — grinding the same early levels
        # every episode stops being income; a new personal-best level
        # always pays in full.
        reward = 0.0
        for t in range(prev_total + 1, int(party_level) + 1):
            reward += self.level_up_reward * self._milestone_refire_scale("level", t)
        return reward

    def _party_depth_bonus(self, env_vars):
        """See party_depth_level_reward in __init__."""
        if self.party_depth_level_reward <= 0:
            return 0.0
        live = env_vars.get("party_live_levels")
        if live is None:
            return 0.0
        ranked = sorted((int(v) for v in live), reverse=True)
        cur = tuple(
            ranked[k] if k < len(ranked) else 0
            for k in range(1, max(1, self.party_depth_ranks))
        )
        prev = self._prev_depth_levels
        self._prev_depth_levels = (len(ranked), cur)
        if prev is None or prev[0] != len(ranked):
            return 0.0
        reward = 0.0
        for rank_idx, (old, new) in enumerate(zip(prev[1], cur), start=2):
            for t in range(old + 1, new + 1):
                reward += self.party_depth_level_reward * self._milestone_refire_scale(
                    "party_depth", rank_idx * 1000 + t
                )
        return reward

    def _global_key_item_bonus(self, key_items_count):
        """Pays per new key item picked up, always."""
        if self._prev_key_items_count is None:
            self._prev_key_items_count = int(key_items_count)
            return 0.0
        prev_count = self._prev_key_items_count
        gained = max(0, int(key_items_count) - prev_count)
        self._prev_key_items_count = int(key_items_count)
        if gained and int(key_items_count) > self.visit_archive.key_items_max():
            self._discoveries_this_episode.append(
                {
                    "type": "key_item",
                    "key": int(key_items_count),
                    "step": int(self.steps),
                }
            )
        self._episode_max_key_items = max(
            self._episode_max_key_items, int(key_items_count)
        )
        reward = 0.0
        for t in range(prev_count + 1, int(key_items_count) + 1):
            reward += self.key_item_pickup_reward * self._milestone_refire_scale(
                "key_item", t
            )
        return reward

    def _battle_progress(self, env_vars):
        """Capped, decaying reward for battle engagement and wins, plus an
        uncapped, checkpoint-style one-time bonus for the first-ever TRAINER
        battle (``battle_type`` 0 -> 2).

        Engagement fires on the ``battle_type`` ``0 -> nonzero`` transition.
        Win fires when ``enemy_hp`` drops to 0 while still in battle (a KO,
        distinct from the player whiteing out or the enemy fleeing/being
        caught). Engagement and win are clamped together per episode, but
        wild (``battle_type == 1``) and trainer (``== 2``) battles draw from
        INDEPENDENT pools — ``battle_reward_episode_cap`` for wild,
        ``trainer_battle_reward_episode_cap`` for trainer — so a long run of
        cheap wild grinding can never saturate the budget a rarer trainer
        fight would otherwise earn from (or vice versa). Each pool is its
        own decay-independent anti-farm backstop.

        The Route 29 rival fight has no reliable "beat the rival" event flag
        (see gym_env.py's ``rival_cherrygrove`` comment — it's a noisy
        sprite-visibility spawn trigger, not a fight-won signal), so it isn't
        special-cased by flag. ``battle_type == 2`` (trainer, as opposed to
        1/wild) IS a clean, already-decoded signal, and this early in the
        curriculum a trainer battle is essentially guaranteed to be that
        fight — bridging the long credit-assignment gap between picking up
        the Mystery Egg and delivering it to Elm. Returns a
        ``(payable, first_trainer_bonus, first_trainer_win_bonus)`` tuple:
        ``payable`` is the existing capped engagement/win reward;
        ``first_trainer_bonus`` is the uncapped, honest/seeded-decayed
        engagement milestone bonus (0.0 after it has already fired once this
        episode); ``first_trainer_win_bonus`` is the analogous uncapped bonus
        for the first-ever TRAINER battle WIN this run — a rarer, more
        valuable event that gets its own one-time salience on top of the
        regular capped win reward (see first_trainer_battle_win_reward).

        Trainer battles (any of them, not just the first) also earn
        ``trainer_battle_premium_multiplier`` on BOTH engagement and win —
        trainer battles are rarer and usually story/progress-relevant, unlike
        cheap, abundant wild encounters. The per-map engagement/win decay
        trackers are keyed by ``(map_key, battle_type)``, not just
        ``map_key``, so grinding wild battles on a map can no longer deplete
        what a trainer battle on that same map would pay (or vice versa) —
        they're genuinely different activities and shouldn't share a decay
        counter. This premium still flows through the normal
        ``battle_reward_episode_cap``/decay/domain-balancing path (unlike the
        uncapped one-time bonus above), so a long episode stumbling into many
        different trainers still saturates at the cap rather than farming a
        new uncapped channel.
        """
        cur_bt = int(env_vars.get("battle_type", 0))
        map_key = (int(env_vars["map_bank"]), int(env_vars["map_num"]))
        decay_key = (map_key, cur_bt)
        trainer_premium = self.trainer_battle_premium_multiplier if cur_bt == 2 else 1.0
        reward = 0.0
        first_trainer_bonus = 0.0

        if (
            self._prev_battle_type is not None
            and self._prev_battle_type == 0
            and cur_bt != 0
        ):
            n = self._battle_engaged_maps.get(decay_key, 0) + 1
            self._battle_engaged_maps[decay_key] = n
            reward += (
                trainer_premium
                * self.battle_engagement_reward
                / (1 + self.battle_decay_coef * (n - 1))
            )
            if cur_bt == 2 and not self._first_trainer_battle_fired_this_episode:
                self._first_trainer_battle_fired_this_episode = True
                self._first_trainer_battle_pending = True
                n_fired = self.visit_archive.first_trainer_battle_fire_count(
                    seeded=self.episode_seeded
                )
                if self.episode_seeded:
                    first_trainer_bonus = (
                        self.first_trainer_battle_seeded_reward
                        / math.sqrt(1.0 + n_fired)
                    )
                else:
                    scale = max(
                        self.first_trainer_battle_honest_floor,
                        1.0 / math.sqrt(1.0 + n_fired),
                    )
                    first_trainer_bonus = (
                        float(self.first_trainer_battle_reward) * scale
                    )
                if not self.visit_archive.first_trainer_battle_ever_fired():
                    self._discoveries_this_episode.append(
                        {
                            "type": "first_trainer_battle",
                            "key": 1,
                            "step": int(self.steps),
                        }
                    )

        first_trainer_win_bonus = 0.0
        if cur_bt != 0:
            enemy_hp = int(env_vars.get("enemy_hp", 0))
            if (
                self._prev_enemy_hp is not None
                and self._prev_enemy_hp > 0
                and enemy_hp == 0
            ):
                n = self._battle_won_maps.get(decay_key, 0) + 1
                self._battle_won_maps[decay_key] = n
                reward += (
                    trainer_premium
                    * self.battle_win_reward
                    / (1 + self.battle_decay_coef * (n - 1))
                )
                if cur_bt == 2:
                    # Trainer wins only — wild-battle KOs are common and
                    # already well-reinforced via battle_win_reward above;
                    # a TRAINER win is the rare event this project most
                    # wants reliably learnt (see module docstring note on
                    # first_trainer_battle_win_reward).
                    self._episode_trainer_wins += 1
                    if not self._first_trainer_win_fired_this_episode:
                        self._first_trainer_win_fired_this_episode = True
                        self._first_trainer_win_pending = True
                        n_win_fired = (
                            self.visit_archive.first_trainer_battle_win_fire_count(
                                seeded=self.episode_seeded
                            )
                        )
                        if self.episode_seeded:
                            first_trainer_win_bonus = (
                                self.first_trainer_battle_win_seeded_reward
                                / math.sqrt(1.0 + n_win_fired)
                            )
                        else:
                            win_scale = max(
                                self.first_trainer_battle_win_honest_floor,
                                1.0 / math.sqrt(1.0 + n_win_fired),
                            )
                            first_trainer_win_bonus = (
                                float(self.first_trainer_battle_win_reward) * win_scale
                            )
                        if not self.visit_archive.first_trainer_battle_win_ever_fired():
                            self._discoveries_this_episode.append(
                                {
                                    "type": "first_trainer_battle_win",
                                    "key": 1,
                                    "step": int(self.steps),
                                }
                            )
            self._prev_enemy_hp = enemy_hp
        else:
            self._prev_enemy_hp = None

        self._prev_battle_type = cur_bt

        if reward <= 0:
            return 0.0, first_trainer_bonus, first_trainer_win_bonus
        if cur_bt == 2:
            headroom = max(
                0.0,
                self.trainer_battle_reward_episode_cap
                - self._battle_reward_paid_trainer,
            )
            payable = min(reward, headroom)
            self._battle_reward_paid_trainer += payable
        else:
            headroom = max(
                0.0, self.battle_reward_episode_cap - self._battle_reward_paid_wild
            )
            payable = min(reward, headroom)
            self._battle_reward_paid_wild += payable
        return payable, first_trainer_bonus, first_trainer_win_bonus

    # A catch's party-size bump and its pokedex_owned bit update don't
    # always land in the same sampled action — the catch animation and the
    # "registered in the Pokédex" screen can land in different steps (each
    # step ends at the next input prompt; see settle.py). Classifying new-vs-duplicate off the same
    # step a catch is detected therefore mislabels some genuine new-species
    # catches as duplicates (pokedex_owned simply hadn't ticked up yet).
    # This window bounds how many steps classification is deferred before
    # giving up and calling it a duplicate.
    _CATCH_CLASSIFY_WINDOW_STEPS = 8

    def _pay_duplicate_catch(self, pending):
        """Apply the decaying, capped duplicate-catch reward for a catch
        that was deferred past _CATCH_CLASSIFY_WINDOW_STEPS without a
        matching pokedex_owned rise. See _catch_progress."""
        self._episode_duplicate_catches += pending["delta"]
        map_key = pending["map_key"]
        n = self._catch_decay_maps.get(map_key, 0) + 1
        self._catch_decay_maps[map_key] = n
        raw = (
            pending["delta"]
            * self.duplicate_catch_reward
            / (1 + self.battle_decay_coef * (n - 1))
        )
        headroom = max(0.0, self.catch_reward_episode_cap - self._catch_reward_paid)
        reward = min(raw, headroom)
        self._catch_reward_paid += reward
        return reward

    def _catch_progress(self, env_vars):
        """Small, capped, decaying reward for catching a Pokémon whose
        species is ALREADY owned (a "duplicate" catch).

        pokedex_owned is a species-owned bitfield popcount (see
        RAM.py.get_pokedex_owned), so it can only increase on a genuinely
        NEW species — that case is already paid, uncapped and highly, by
        _global_pokedex_bonus via pokedex_owned_reward. This method handles
        the complementary case: party_size went up (something was caught)
        but pokedex_owned did NOT (we already had that species) — currently
        worth nothing at all. A small reward here keeps "catching is good"
        reinforcing once per-species novelty runs out, without competing
        with or double-paying the big new-species signal.

        Detection is gated to ``battle_type == 1`` (wild) on either this
        step or the immediately preceding one (tracked independently via
        ``_prev_catch_battle_type``, not ``_battle_progress``'s
        ``_prev_battle_type`` -- that one is already overwritten with the
        current step's value by the time this method runs, since
        ``_battle_progress`` is called first each step), so a starter
        pickup, the Mystery Egg hand-in, or any other overworld party-size
        change (none of which ever have a wild battle_type adjacent to
        them) can never be mistaken for a catch. Decays per-map like the battle rewards
        above and is clamped to its own ``catch_reward_episode_cap`` —
        separate from ``battle_reward_episode_cap`` since this is the
        ``catching`` domain, not ``battle``.

        New-vs-duplicate classification is deferred (see
        _CATCH_CLASSIFY_WINDOW_STEPS) rather than read off the same step a
        catch is detected — only the classification is delayed, not the
        new-species payment, which already runs on its own clock via
        _global_pokedex_bonus the moment pokedex_owned actually rises.
        """
        party_size = int(env_vars["party_info"][0])
        cur_owned = int(env_vars["pokedex_owned"])
        cur_bt = int(env_vars.get("battle_type", 0))

        if self._prev_catch_party_size is None:
            self._prev_catch_party_size = party_size
            self._prev_catch_pokedex_owned = cur_owned
            self._prev_catch_battle_type = cur_bt
            if cur_bt == 1:
                self._catch_battle_owned_start = cur_owned
            return 0.0

        # Snapshot the owned count from the step BEFORE a wild battle began.
        # Crystal sets the caught species' owned bit (SetSeenAndCaughtMon)
        # BEFORE adding it to the party, so comparing against the previous
        # step's owned count at party-add time — the 2026-10-24 version —
        # always saw "no rise" and labelled every catch a duplicate (85
        # honest catches, 0 new species). Evolution happens after the battle
        # ends, so an owned rise inside a wild battle that ends in a party
        # add is a new-species catch.
        if cur_bt == 1 and self._prev_catch_battle_type != 1:
            self._catch_battle_owned_start = self._prev_catch_pokedex_owned
        elif cur_bt != 1 and self._prev_catch_battle_type != 1:
            self._catch_battle_owned_start = None

        reward = 0.0

        if self._pending_catch is not None:
            if cur_owned > self._pending_catch["owned_before"]:
                reward += self._pay_species_catch(self._pending_catch["delta"])
                self._pending_catch = None
            elif (
                self.steps - self._pending_catch["step"]
                >= self._CATCH_CLASSIFY_WINDOW_STEPS
            ):
                reward += self._pay_duplicate_catch(self._pending_catch)
                self._pending_catch = None

        delta = party_size - self._prev_catch_party_size
        was_wild = cur_bt == 1 or self._prev_catch_battle_type == 1
        if delta > 0 and was_wild:
            self._episode_catches += delta
            if self._pending_catch is not None:
                # A second catch arrived before the first finished its
                # classification window — resolve the stale one as a
                # duplicate now rather than silently overwrite it.
                reward += self._pay_duplicate_catch(self._pending_catch)
                self._pending_catch = None
            owned_before = (
                self._catch_battle_owned_start
                if self._catch_battle_owned_start is not None
                else self._prev_catch_pokedex_owned
            )
            pending = {
                "delta": delta,
                "owned_before": owned_before,
                "step": self.steps,
                "map_key": (int(env_vars["map_bank"]), int(env_vars["map_num"])),
            }
            if cur_owned > owned_before:
                reward += self._pay_species_catch(delta)
                # Consumed: a later party add in the same battle must not
                # reuse this owned rise.
                self._catch_battle_owned_start = cur_owned
            else:
                # Owned bit not visible yet — classify within the window.
                self._pending_catch = pending

        self._prev_catch_party_size = party_size
        self._prev_catch_pokedex_owned = cur_owned
        self._prev_catch_battle_type = cur_bt
        return reward

    def _pay_species_catch(self, delta):
        """Count (and, with species_catch_reward_enabled, pay) ``delta``
        confirmed new-species wild catches. Keyed on the k-th new species
        caught THIS episode, depleted run-wide like every milestone but
        floored at species_catch_reward_floor so catching never stops being
        worth a ball."""
        reward = 0.0
        for _ in range(int(delta)):
            self._episode_new_species_catches += 1
            if not self.species_catch_reward_enabled:
                continue
            scale = self._milestone_refire_scale(
                "species_catch", self._episode_new_species_catches
            )
            reward += self.species_catch_reward * max(
                self.species_catch_reward_floor, scale
            )
        return reward

    def _new_map_bonus(self, env_vars):
        """Flat, per-episode bonus for reaching new territory this episode.

        Pays ``new_map_reward`` on first entry to a (map_bank, map_num) this
        episode, plus an additional ``new_bank_reward`` the first time a whole
        new BANK (region) is entered this episode. Both fire once per episode.

        By default both are FLAT (no run-wide decay). With ``map_lifelong_decay``
        on, each payout is multiplied by ``1/sqrt(1 + run-wide entry count)``
        (map count for the map term, bank count for the bank term), so touring
        a map/region the run has already entered thousands of times pays ~0
        while a genuinely-new map/bank still pays full. This dissolves the
        "re-tour the known building cluster every episode for a flat map
        bonus" optimum. Unlike the old depletion-plus-floor scheme, there is
        NO floor and it is a strict novelty signal (rarer territory pays more),
        so it can't invert into re-sweeping out-paying discovery.

        Also updates ``explored_tiles`` for the observation layer.
        Reward is deferred during scripted overlays (player position is
        stale) and paid on the first unscripted step still on that map, so a
        map whose entry starts a scene (Elm's lab) still pays; the episode's
        first map is waived, as before (it is the reset baseline step). The
        bookkeeping (``explored_maps`` / ``_recent_maps_list``
        / ``_maps_to_record``) always runs on first entry regardless of
        script state — otherwise a map whose first-ever entry happens to
        land on a scripted transition (a door/warp frame) would be silently
        and permanently dropped from the persistent archive, every episode
        it's rediscovered the exact same way.
        """
        bank, num = int(env_vars["map_bank"]), int(env_vars["map_num"])
        map_key = (bank, num)
        loc = (env_vars["X"], env_vars["Y"], bank, num)
        self.explored_tiles.add(loc)
        reward = 0.0
        first_map_of_episode = not self.explored_maps
        if map_key not in self.explored_maps:
            self.explored_maps.add(map_key)
            if map_key not in self._recent_maps_list:
                self._recent_maps_list.append(map_key)
            self._maps_to_record.add((*map_key, self.episode_seeded))
            if self.visit_archive.map_count(bank, num) == 0:
                # Genuinely never recorded before (as of the archive's last
                # broadcast) — a real run-wide discovery for the diagnostic
                # discovery-order log (never read by reward/observation).
                self._discoveries_this_episode.append(
                    {"type": "map", "key": [bank, num], "step": int(self.steps)}
                )
        script_active = env_vars.get("script_active", False)
        if map_key not in self._new_map_paid and (
            first_map_of_episode or not script_active
        ):
            self._new_map_paid.add(map_key)
            new_bank = bank not in self.explored_banks
            self.explored_banks.add(bank)
            if not script_active:
                if self.map_lifelong_decay:
                    reward += self.new_map_reward / math.sqrt(
                        1.0
                        + self.visit_archive.map_count(
                            bank, num, seeded=self.episode_seeded
                        )
                    )
                    if new_bank:
                        reward += self.new_bank_reward / math.sqrt(
                            1.0
                            + self.visit_archive.bank_count(
                                bank, seeded=self.episode_seeded
                            )
                        )
                else:
                    reward += self.new_map_reward
                    if new_bank:
                        reward += self.new_bank_reward
        return reward

    def _frontier_rung_entry_bonus(self, env_vars):
        """Paid on the step a map is first entered this episode, if that map
        is a current frontier rung. Paid during scripted overlays too: the
        map id is valid on a warp frame even when the position is stale, and
        door/gate entries are exactly those frames."""
        if self.frontier_rung_entry_reward <= 0:
            return 0.0
        rung = map_rung_id(env_vars["map_bank"], env_vars["map_num"])
        if rung not in self.visit_archive.rc_targets():
            return 0.0
        scale = (
            self.competence_scale(rung) if self.checkpoint_competence_gating else 1.0
        )
        return self.frontier_rung_entry_reward * scale

    def _frontier_novelty_bonus(self, env_vars):
        """Per-episode coverage reward: ``frontier_novelty_bonus`` for the
        first step onto each cell THIS episode.

        A cell pays at most once per episode (``_novel_cells_this_episode``,
        so wiggling can't farm it within an episode). By default the payout
        is FLAT — every episode is its own exploration problem and covering
        genuinely-new-this-episode ground always pays the same, so the only
        way to earn more is to reach further than you have this episode.

        Optional NGU lifelong term (``frontier_lifelong_decay``, default
        off): multiply by ``floor + (1-floor)/sqrt(1 + N_origin)``, where
        ``N_origin`` is the completed-episode reach count for this episode's
        honest/seeded provenance.

        Also maintains the ``last_cell_novel`` / ``steps_since_novel_cell``
        bookkeeping the stagnation-truncation counter reads, and queues
        genuinely novel (first-this-episode) cells into ``_cells_to_record``
        so the agent can merge them into the persistent archive at episode
        end (used for the optional lifelong term and the discovery log).

        Gated on ``script_active`` — during cutscenes / menus the player
        position is stale.
        """
        self._last_cell_novel = False
        self._steps_since_novel_cell += 1
        if env_vars.get("script_active", False):
            return 0.0
        mb, mn = env_vars["map_bank"], env_vars["map_num"]
        x, y = env_vars["X"], env_vars["Y"]
        cell = self.visit_archive.cell_key(mb, mn, x, y)
        # Already paid at the current reward epoch (since episode start, or
        # since the last story-flag re-open): no further pay until the next
        # re-open. Blocks in-episode wiggling from farming a cell.
        if cell in self._novel_cells_this_episode:
            return 0.0
        # A cell in the true-history set has been walked before this episode:
        # after a flag re-open it re-pays at the discounted revisit rate;
        # genuinely-new-this-episode ground pays full. Before any re-open the
        # two sets are identical, so this branch never triggers and behaviour
        # is exactly the old flat per-episode coverage.
        is_revisit = cell in self._ever_visited_cells_this_episode
        self._novel_cells_this_episode.add(cell)
        self._ever_visited_cells_this_episode.add(cell)
        # Carry provenance in-band because the existing terminal-info/archive
        # merge API intentionally has no separate episode metadata argument.
        self._cells_to_record.add((*cell, self.episode_seeded))
        # Any PAID step (full or discounted) counts as progress for the
        # stagnation watchdog, so a productive backtrack through re-opened
        # ground is not truncated as a stall.
        self._last_cell_novel = True
        self._steps_since_novel_cell = 0
        if is_revisit:
            self._episode_frontier_revisit_cells += 1
        else:
            self._episode_frontier_new_cells += 1

        if self.frontier_novelty_bonus <= 0:
            return 0.0
        scale = self._current_revisit_scale if is_revisit else 1.0
        if self.frontier_lifelong_decay:
            persistent_visits = self.visit_archive.count(
                mb, mn, x, y, seeded=self.episode_seeded
            )
            lifelong_scale = self.frontier_lifelong_decay_floor + (
                (1.0 - self.frontier_lifelong_decay_floor)
                / math.sqrt(1.0 + persistent_visits)
            )
            reward = float(self.frontier_novelty_bonus) * scale * lifelong_scale
        else:
            reward = float(self.frontier_novelty_bonus) * scale
        if is_revisit:
            self._episode_frontier_revisit_reward += reward
        else:
            self._episode_frontier_new_reward += reward
        return reward

    def _menu_novelty_bonus(self, env_vars):
        """Per-episode coverage novelty over the UI/menu context.

        Keys on ``(battle_type, ui_byte, map_handler_byte)`` — the discrete
        mode bytes that distinguish overworld from a battle's fight menu, bag,
        ball pocket, party-switch screen, etc. Pays ``menu_novelty_bonus`` the
        first time each distinct context is reached this reward epoch, at the
        discounted rate for a context seen earlier this episode (mirroring the
        cell revisit logic, and re-opened by a story-flag flip the same way).
        This makes exploring the menu tree intrinsically worthwhile so a
        saturated battle policy is pulled to try the bag / switch, without any
        hardcoded per-action reward. Bounded (finite contexts, once per epoch
        each) so it cannot be farmed. Not gated on ``script_active`` — the menu
        bytes are exactly the states we want to reward reaching."""
        if self.menu_novelty_bonus <= 0:
            return 0.0
        key = (
            int(env_vars.get("battle_type", 0)),
            int(env_vars.get("ui_byte", 0)),
            int(env_vars.get("map_handler_byte", 0)),
        )
        if key in self._novel_menu_states_this_episode:
            return 0.0
        is_revisit = key in self._ever_menu_states_this_episode
        self._novel_menu_states_this_episode.add(key)
        self._ever_menu_states_this_episode.add(key)
        scale = self._current_revisit_scale if is_revisit else 1.0
        return float(self.menu_novelty_bonus) * scale

    def _detect_event_fires(self, story_flags):
        """Return ``[(bit, run_wide_fire_count), ...]`` for every event-flag
        bit that flipped 0->1 for the FIRST time THIS episode, over the whole
        wEventFlags region (0xDA72-0xDB71) — the dense interaction signal the
        curated ~48-flag milestone table lacks. Marks each as fired (so it pays
        at most once per episode) and queues it for the archive's run-wide
        ledger. Snapshots the flag bytes on the first call so flags already set
        at episode start (baked into the save-state — e.g. a Go-Explore seed)
        never fire. Excludes non-monotonic bits (``event_novelty_exclude_flags``).

        Backs BOTH the event-novelty reward (_event_novelty_bonus) and
        flag-state Go-Explore capture (gym_env reads _last_step_event_fires),
        so it runs whenever either is on. Not gated on ``script_active`` — an
        event flag flipping DURING a cutscene is exactly the signal we want
        (that's when NPC/story flags are set).
        """
        cur = np.asarray(story_flags, dtype=np.uint8)
        if self._event_flags_initial is None:
            self._event_flags_initial = cur.copy()
            return []
        # Bytes with at least one bit newly set vs episode start. unpackbits is
        # little-endian so bit index == flag_num convention (LSB-first within a
        # byte), matching _DERIVED_FLAG_TABLE's flag_num // 8, % 8.
        newly_set_bytes = cur & ~self._event_flags_initial
        if not newly_set_bytes.any():
            return []
        fired_bits = np.flatnonzero(np.unpackbits(newly_set_bytes, bitorder="little"))
        fires = []
        for bit in fired_bits.tolist():
            if bit in self._event_flags_fired or bit in self._event_novelty_exclude:
                continue
            self._event_flags_fired.add(bit)
            self._event_flags_fired_pending.add(int(bit))
            fires.append((int(bit), self.visit_archive.event_flag_fire_count(bit)))
        return fires

    def _event_novelty_bonus(self):
        """Pay ``event_novelty_bonus`` for each event-flag bit that fired this
        step (see _detect_event_fires), depleted by ``1/sqrt(1 + run-wide fire
        count)`` — full for a genuinely-new interaction, ~0 for a bit that
        flips every episode (clock/sprite churn). Reads the fires detected in
        calculate_reward; off unless ``event_novelty_enabled``."""
        if not self.event_novelty_enabled or self.event_novelty_bonus <= 0:
            return 0.0
        reward = 0.0
        for _bit, n in self._last_step_event_fires:
            reward += self.event_novelty_bonus / math.sqrt(1.0 + n)
        return reward

    def rare_event_fires(self, count_max):
        """Event-flag bits that fired THIS step whose run-wide fire count is
        <= count_max — the rare-flag signal gym_env uses to snapshot a
        'verge of the next event' Go-Explore state."""
        return [(b, n) for (b, n) in self._last_step_event_fires if n <= count_max]

    def event_fires(self):
        """All event-flag transitions detected on the current step."""
        return list(self._last_step_event_fires)

    def checkpoint_fires(self):
        """Durable checkpoint flags that transitioned on the current step."""
        return list(self._last_step_checkpoint_fires)

    def milestone_fires(self):
        """Priced trainer story-milestone rungs (trainer_rung_id) that fired
        on the current step — e.g. 524289, first battle with Falkner. Kept
        apart from checkpoint_fires so the flag-only consumers of that list
        are unchanged; gym_env's reverse-curriculum capture reads both when
        reverse_curriculum_milestone_rungs is on (v8 plan I2)."""
        return list(self._last_step_milestone_fires)

    # ------------------------------------------------------------------ #
    # Progress queries (used by RAM observation builder & plotting)       #
    # ------------------------------------------------------------------ #

    def get_progress(self):
        return {
            "Steps": self.steps,
            "Goals Reached": self.goals.N_goals,
            "Explored Tiles": len(self.explored_tiles),
            "Maps Visited (episode)": len(self.goals._maps_seen_this_episode),
            "Banks Visited (episode)": len(
                {bank for (bank, _) in self.goals._maps_seen_this_episode}
            ),
            "Flag Fires": self.goals.flag_goals_completed,
            "Whiteouts": self.whiteouts,
            "Cumulative Reward": self.cumulative_reward,
        }

    def explored_tile_count(self):
        return len(self.explored_tiles)

    def recent_maps_visited(self):
        """Last _recent_maps_n unique maps entered during the training portion
        of this episode, in visit order (oldest first). Padded with (0, 0)
        at the front when fewer maps have been entered, so the RAM vector
        index is stable across steps and episodes."""
        recent = self._recent_maps_list[-self._recent_maps_n :]
        pad = self._recent_maps_n - len(recent)
        return [(0, 0)] * pad + list(recent)

    def last_cell_novel_flag(self):
        """1.0 if the current cell had not been visited yet this episode
        (as of the most recent ``calculate_reward`` call), else 0.0."""
        return 1.0 if self._last_cell_novel else 0.0

    def steps_since_novel_cell(self):
        """Steps since a not-yet-visited-this-episode cell was last
        stepped onto. Lets the policy directly perceive "I've been
        retreading ground for a while" instead of only inferring it
        through reward."""
        return self._steps_since_novel_cell

    def stagnation_fraction(self):
        """Fraction of the stagnation-truncation budget consumed, in [0, 1].

        ``_stagnation_steps`` counts consecutive FREE-WALKING steps with no
        new-this-episode cell (it freezes during battles/scripts, exactly
        like the watchdog that truncates on it), so this reaches 1.0 the step
        the watchdog fires. Exposed in the RAM vector as the ``stagnation_
        clock`` feature: it de-aliases "just arrived at this tile" from "stuck
        here for hundreds of steps" (identical otherwise), and is the same
        signal the behaviour-time stuck-temperature ramp keys off. Returns 0.0
        when the watchdog is disabled (no meaningful clock).

        Inside a battle the walking clock is frozen, so this also takes the
        battle watchdog's fraction (consecutive battle steps with no HP change
        on either side; 0 outside battle). Without it the temperature ramp
        never engaged in a stuck fight: open_world_v2 honest episodes spent
        3k+ steps selecting RUN in the post-egg rival battle (no escape from a
        trainer battle) until the battle watchdog truncated them."""
        walk = (
            min(1.0, self._stagnation_steps / float(self._stagnation_limit))
            if self._stagnation_limit > 0
            else 0.0
        )
        battle = (
            min(
                1.0,
                self._battle_stagnation_steps / float(self._battle_stagnation_limit),
            )
            if self._battle_stagnation_limit > 0
            else 0.0
        )
        return max(walk, battle)

    def screen_visited(self, env_vars, rows, cols, player_row, player_col):
        """Row-major ``rows x cols`` grid over the screen (one cell per player
        step, the player at ``(player_row, player_col)``): 1.0 where that
        cell was visited THIS episode. The policy's "where have I been
        around me" sense, in the same frame as the screen grid's terrain.

        Reads ``_ever_visited_cells_this_episode`` (the monotonic episode
        history, not the paid gate a story flag re-opens), quantised to the
        visit archive's cells. All zeros during a scripted overlay, when the
        position is stale."""
        if env_vars.get("script_active", False):
            return [0.0] * (rows * cols)
        mb, mn = env_vars["map_bank"], env_vars["map_num"]
        x, y = int(env_vars["X"]), int(env_vars["Y"])
        seen = self._ever_visited_cells_this_episode
        key = self.visit_archive.cell_key
        return [
            1.0 if key(mb, mn, x + c - player_col, y + r - player_row) in seen else 0.0
            for r in range(rows)
            for c in range(cols)
        ]

    def n_location_goals_completed(self):
        return 0

    def n_pokedex_goals_completed(self):
        return self.goals.n_pokedex_goals_completed()

    def n_level_goals_completed(self):
        return self.goals.n_level_goals_completed()

    def n_xp_goals_completed(self):
        return self.goals.n_xp_goals_completed()

    def n_flag_goals_completed(self):
        return self.goals.n_flag_goals_completed()

    def n_map_goals_completed(self):
        return self.goals.n_map_goals_completed()
