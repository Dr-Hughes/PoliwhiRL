# 05 — Post-Falkner run (`post_falkner_v8`): Slowpoke Well and beyond

Written 2026-12-06, before `pre_falkner_v8` finished. The aim: start most episodes past Falkner,
train long enough to see how far the story goes (Slowpoke Well, Bugsy, Ilex Forest, Goldenrod),
and record enough per episode to say exactly where and why progress stops.

## Design

| Choice | Setting | Why |
|---|---|---|
| Policy | Warm start from `pre_falkner_v8` `best_goal` (rollout 2093; the final checkpoint regressed, see 04), value head kept | Keeps v8's battle, catching and navigation skill. The reward economy is unchanged, so the critic transfers |
| Start | `state_path: post_falkner.state` (Violet Gym, just after the win; Quilava Lv 16, 1 ball, no potions, 1,462 money) | Honest episodes now measure competence *from past Falkner*. Go-Explore and the reverse curriculum seed deeper still |
| Archive | Carried (`warm_start_archive`), with `frontier_lifelong_decay` on (no floor) | Coverage pays `1/sqrt(1 + honest visits)` per cell, so v8's well-walked ground pays about 5% and new ground (Route 32 south, Union Cave) pays in full. Without the decay, coverage is per-episode and the carried archive changes nothing: attempt 3 walked back east for coverage (see 04) |
| Curriculum state | Not carried (`warm_start_curriculum: false`, new option) | Flags already set in the start state (30, 31, 66, 1213…) never fire again. Carried targets would sit in `rc_targets` with a falling rate and pull seeds back behind the start |
| Seeding | `goexplore_seed_fraction` 0.6, probe fraction 0.25 | About half of all episodes honest from post-Falkner, half seeded from deeper captures |
| Priced trainer milestones | Falkner and Bugsy (reward 5 each) | Same mechanism as v8; Bugsy is the next gym battle |
| Length | 8,000 rollouts (about 20 h at 9 s), no goal stop | "Given long enough". Checkpoints every 50 rollouts, so it can be stopped any time |
| Regression guard | Ladder probe from `start.state` every 800 rollouts | Detects forgetting of the pre-Falkner legs |
| Progress measure | Continuation probe from `post_falkner.state` (17 goals: Togepi egg → Union Cave → Azalea → Kurt → Slowpoke Well B1F/B2F → cleared → Bugsy → Ilex → Cut → Goldenrod), every 800 rollouts, 4 × 32,768 steps | A fixed-start, comparable measure of how far the policy gets |

## Where-it-stalls instrumentation

New for this run (the running v8 does not have them):

- **Behaviour tracker:**
  - `map_first_steps`: first-entry step per map.
  - End state: `hp_end`, `pp_end`, `lead_attack_pp_end`, `able_end`, `in_battle_end`.
  - Stall timing: `last_new_map_step`, `maps_entered`.
  - Shop use: `mart_visits`, `mart_steps`, `mart_menu_steps`.
- **`tools/funnel_report.py`:**
  - Places every episode on the story ladder: flag fires, map first entries, priced trainer
    battles.
  - Prints the funnel: reach rate, conversion from the previous rung, median leg steps.
  - Prints reach rates per episode bucket.
  - Groups episodes by the last rung reached. For each group: why they ended, where (final map
    and cell), and in what state (HP, lead attack PP, able share, whiteouts, still in battle,
    steps since the last new map, top level, party size).
  - `--config configs/stages/post_falkner_v8.json` uses the run's own probe ladder.

A stall group's signature points at the cause:

| Signature | Likely cause |
|---|---|
| Ends by stagnation, high `steps_since_new_map`, healthy party, same few final cells | Navigation or a gate (an NPC block, a needed item or HM, a missing story trigger) |
| Low `hp_end` or `lead_attack_pp_end`, many whiteouts, `in_battle_end` | Battle strength or healing |
| Final cells inside a building or menu, high `menu_steps` | Dialogue or menu competence |
| Seeded episodes pass the rung but honest ones do not | Reaching it is the problem; the leg after it is learnable |

## How it is judged

On honest episodes and the continuation probe, never on seeded reward (AGENTS.md):

1. Continuation-probe reach per goal at each 800-rollout probe. This is the headline.
2. `funnel_report.py` on honest episodes, in buckets: which rung is the current wall, and its
   stall signature.
3. The ladder probe from `start.state` staying near v8's level (flags 30/31/66). Falling means
   forgetting. Then consider mixing `start.state` back into the start distribution.
4. Optimisation health as in v8 (entropy band, KL, clip, explained variance).

Checks at rollouts 400, 800, then every 800, logged in `04-progress-log.md`.

## Launch

Launched 2026-12-07 from `best_goal` weights plus the final archive, after a 20-rollout smoke:

```
uv run python main.py --use_config configs/stages/post_falkner_v8.json
```

Before-numbers to beat (v8 `best_goal` from the post-Falkner save, 32 × 16,384 steps): Togepi egg
3%, Route 32 Pokémon Centre and everything after 0%, 22.4 maps per episode.
