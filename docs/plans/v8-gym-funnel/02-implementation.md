# 02 — Implementation

Each item names the files it touches, the design, and how it is switched on. Items marked
*conditional* are decided from the M3 baseline (see 04-progress-log.md for the decision).

## Measurement code (M1–M6)

| Item | Files | Notes |
|---|---|---|
| M1 battle ledger | new `PoliwhiRL/environment/battle_ledger.py`; `rewards.py` (feed each valid step, reset per episode, export in `get_episode_event_counts`); `vec_ppo_agent.py` (append `episode_battles`); `training_health_report.py` (Battles section) | A pure class fed `env_vars` plus the step's whiteout / catch / KO signals already computed in `Rewards`, so it adds no RAM reads. Diagnostic only, never read by the reward path. Capped at 256 records per episode so a pathological episode can't bloat `info.pth`. |
| M2 funnel view | `training_health_report.py` (`--funnel`, `--seeded`, auto-funnel for RC rank-1 maps) | Reads `visit_archive.cells` / `honest_cell_counts`. |
| M3 segment eval | new `tools/segment_eval.py` | One worker process per episode on CPU (`torch.set_num_threads(1)`); the model is built exactly as `model_evaluator.run_inference` builds it and sampled through `PPOModel.get_action`, as the probes are. The checkpoint's visit archive is loaded into each env, as `_run_probe_pass` does. |
| M4 shaping test | new `tests/test_shaping_invariance.py`; `training_health_report.py` label | Test first; the label goes in only if the test passes. |
| M5 RC-ring health | `training_health_report.py` | Reads `curriculum_state.rc_pool` and the configured interval from `run_config` (falls back to the CLI flag `--rc-interval`). |
| M6 world exhausted | `training_health_report.py` (archive-growth section) | Pure function over `episode_archive_size` and `discovery_log`. |

## I1 — RC ring: defer dropped slots, log-spaced ranks (main intervention)

**Problem (measured).** `gym_env._maybe_buffer_rc_state` saves only when
`steps % reverse_curriculum_interval == 0` and the frame is clean. A due slot that lands in a battle
or script is lost, not deferred. With the v7 interval of 512 the nearest start for flag 1213 is 901
steps back (Sprout Tower 3F), and the spacing is linear, so walking the curriculum back 8 ranks
covers a fixed 4096 steps whatever the segment needs.

**Design.**

1. **Defer.** A due slot sets a pending flag; the next clean step saves the state. Always on: the
   old behaviour is a bug.
2. **Log-spaced ring** (`reverse_curriculum_ring: "log"`). States are offered every
   `reverse_curriculum_interval` steps (v8: 64). A pure `LogSpacedRing` (new
   `PoliwhiRL/environment/rc_ring.py`) keeps at most two states per age level, where level =
   ⌊log2(age / base)⌋, keeping the youngest and oldest of each level, and drops anything older than
   `reverse_curriculum_horizon` (v8: 8192). Result: rank 1 within about one base interval of the
   fire, and consecutive ranks roughly a factor of 2 apart (properties checked by unit test, not
   assumed). Rank promotion in the agent is unchanged; it simply walks a doubling distance, which is
   the reverse-curriculum shape we want (start next to the goal, back off geometrically).
3. `"linear"` (the default) keeps today's deque, so old configs and the v7 smoke tests behave as
   before apart from the deferral fix.

**Memory.** About 16 states × ~196 KB ≈ 3 MB per env (v7: 16 × 196 KB as well).

**Persisted pools.** Captures already carry `rc_rank` and `rc_distance`; nothing in the pool
format changes. A v7 pool loaded into a v8 run is mixed-spacing; v8 is a fresh run, so that does not
arise.

## I2 — Priced trainer milestones as RC targets (*conditional*)

**When:** the M3 baseline shows most gym-entering episodes are lost **before** the Falkner battle
starts (funnel and trainer-battle outcomes).

**Design.** `gym_env._maybe_capture_reverse_curriculum` also treats a fire of a `story_milestones`
trainer rung (the rung the goal-stop monitor reads, e.g. 524289) as `fired`. The agent records
honest fires of those rungs into the same competence window as flags, so the existing weak-rung
selection can choose them. General: any priced trainer milestone becomes an RC rung, with no
per-gym code.

## I3 — Battle survival (*conditional*)

**When:** M1/M3 show Falkner losses come with a lower `top_level` or `hp_start` than wins. The
option, chosen from the data and recorded in the progress log, is drawn from:

- (a) **None**, if I1's practice starts lift the win rate on their own: a smoke-run RC success
  on 1213 rank 1 ≥ 50% means practice was the limit, not stats.
- (b) **Price arriving ready:** pay the existing `level` channel on the party's top level as well as
  the lead's (a general change; still deduped per episode by `_milestone_refire_scale`).

Nothing Falkner-specific is considered.

## I4 — Best-goal checkpoint for the hand-over

`GoalStopMonitor` also keeps a window of honest wins (the same length as the reach window), with
`goal_score()` = honest wins in the last `goal_stop_reach_window` honest episodes.
`VecPPOAgent._save_model` writes `Checkpoints/best_goal/` (weights + `info.pth`) whenever that score
strictly beats the best so far (the best is persisted in the monitor state). The post-Falkner config
can then load `best_goal` instead of the last save, so the hand-over policy is the one that actually
won most, not one that drifted in the tail (v7's last bucket lost 20% of honest coverage).

## I5 — `configs/stages/pre_falkner_v8.json`

Extends `pre_falkner_v7.json`; changes only:

- `output_base_dir` / `load_checkpoint` → `pre_falkner_v8`;
- `reverse_curriculum_ring: "log"`, `reverse_curriculum_interval: 64`,
  `reverse_curriculum_horizon: 8192`, `reverse_curriculum_buffer_size` unused in log mode;
- I2 / I3 settings only if adopted;
- `party_depth_level_reward: 6` (I7) and `aux_outcome_class_balance: true` (I9).

**Held, on purpose:** `ppo_target_kl` stays 0.02 and the trunk geometry is unchanged. The KL
change remains an open owner decision, best tested in its own run.

**Attribution, revised before launch.** The plan first kept v8 to one main intervention (the RC
ring). Before launch the owner asked for catching, healing, switching and team levelling to be
considered, and for an architecture review. Items I7–I9 came out of that. The run therefore changes
four things at once: the ring, party depth, the battle block, and the aux weighting. The battle
block changes the observation size, so v8 trains **from scratch** and cannot warm-start from v7.
To attribute the result afterwards, use the segment eval (M3) on fixed states. The battle ledger
separates battle competence (I7/I8) from reaching the gym (I1).

## I7 — Party depth reward (team levelling)

`rewards._party_depth_bonus`, config `party_depth_level_reward` (default 0, v8 6) and
`party_depth_ranks` (default 3). It pays once per level threshold of the 2nd..Kth highest live
(non-egg) party levels, keyed `("party_depth", rank * 1000 + level)` through
`_milestone_refire_scale`. That gives per-episode dedup plus run-wide 1/sqrt(1+n) decay, so the
same team level is not a farm across episodes. On a party-size change it rebaselines without
paying, so a catch or a deposit is not itself a level-up. It counts in the milestone domain;
the breakdown key is `party_depth`.

Why: the baseline segment eval showed that party depth and HP separate Falkner wins from losses,
and the lead's level does not. Levelling the lead alone is already paid by `level`. Levelling the
bench is the "beneficial but hard to see" part, so it gets its own channel. It also gives a
reason to switch in battle (experience goes to whoever took part) and to catch: a new member has
a low level, so its first levels are cheap.

## I8 — Battle decision block in the observation

`RAM.get_battle_block()` → env var `battle_block` → `obs_layout.BATTLE_BLOCK_KEYS` (58 floats,
appended to the scalars):

- the active mon's 4 moves × (damaging, power/120, type effectiveness against the enemy's types,
  STAB, PP fraction including PP-ups);
- 6 party slots × (present, HP fraction, fainted, level/100, active, best effectiveness of the
  slot's damaging moves with PP left against the enemy);
- active level/100 and HP-healing items held (/10).

Move types and the type chart are decoded from the ROM (`load_move_types`, `load_type_chart`,
the TypeMatchups table, which a signature search finds at 0x34BB1). Before this, the policy could
see the matchup types and the lead's HP, but not what its moves do against the enemy, nor
anything about the bench. Switching and move choice were therefore guesswork from pixels. This
was the architecture review's first recommendation.

## I9 — Class-balanced auxiliary outcome loss

`aux_outcome_class_balance` sets the next-outcome cross-entropy to use inverse-frequency class
weights from the batch, capped by `aux_outcome_max_class_weight` (10). It also logs balanced
accuracy as `rollout_aux_outcome_bal_acc`. Unweighted, "moved" and "other" dominate the batch, so
the head can score high accuracy while never predicting `battle_started` or `map_changed`. Those
are the affordances it exists to learn. This was the review's second recommendation.

## Considered and not adopted (owner question, 2026-12-06)

| Behaviour | Decision | Why |
|---|---|---|
| Catching | No change to the catch reward | Catches already pay (new species only, via `pokedex` and catch classification). Duplicates pay 0 because that was a farm (2026-10-23). `pokeball_count` is observed. I7 adds an indirect reason: new members level cheaply. |
| Healing at a Pokémon Center | No direct reward | A heal event can be farmed: walk in, heal, leave, repeat. Healing is already valued through resource potential shaping, which counts the party HP/PP rise, and that term is invariant under the shaping test (M4). The whiteout penalty counts too. I8 adds `heal_items` and per-slot HP so the need is visible. |
| Switching in battle | No direct reward | A switch action can be farmed (switch back and forth), and it is only good when it changes the outcome. I8 makes the information for a good switch visible (bench HP, best effectiveness), and I7 pays for the bench's levels. The battle outcome rewards stay the judge. |
| Architecture rewrite | Not done | The review found no fundamental bottleneck: the trunk/CNN capacity is not what limits v7, as the Capacity section shows. Adopted: I8 and I9. Deferred to an A/B: attention pooling over the event memory in place of the current pooling. |

## I6 — Docs

Rewrite `docs/status.md` around v7's result and this plan; add the plan to `docs/README.md`; close
`docs/v6-run-issues-2026-11-01.md` issues 1 (world exhausted) and 4 (if M4 passes).

## Dropped, with reasons

| Earlier idea | Why dropped |
|---|---|
| Key talk novelty on world state, to fix "won't start the battle" | The funnel contradicts it: episodes stop on the way up the gym, not next to Falkner. |
| Reset the stagnation clock on battle start | Already covered: `stagnation_resets_on_progress` is on in v7, battle steps don't count toward the clock, and trainer wins reset it (`rewards.py`, stagnation accounting). |
| Longer episodes | The deepest fires are near the budget because reaching the gym is slow; I1 targets that cost. |
| LR anneal after saturation | No evidence yet that it would help; I4 makes the hand-over immune to tail drift instead. Revisit if v8's tail regresses again. |
| `ppo_target_kl` 0.03 | Held to keep the run attributable (see I5). |
