# 01 — Measurement

Every number here is computed from **honest** episodes unless a line says otherwise. Seeded
episodes start deep in solved territory (AGENTS.md).

## Baselines (from `pre_falkner_v7`, read 2026-12-06)

| Quantity | Value | Source |
|---|---|---|
| Honest Falkner battles entered (last 200 honest) | 17 (8.5%) | `episode_milestone_fire_steps`, rung 524289 |
| Honest Falkner wins (last 200 honest) | 3 (18% of entered) | `episode_flag_fire_steps`, flag 1213 |
| Goal-stop | not latched: 18 entered, 3 won, 3 of last 10 | `curriculum_state.goal_stop` |
| Violet Gym funnel (honest episodes per cell) | entrance ≈191 → middle 32 → top rows ≈18 → Falkner row ≈5 | `visit_archive.honest_cell_counts`, map (10, 7) |
| Probe from the game start, rollout 4000 | Entered gym 90%, battled Falkner 0% | `probe_goal_rates` |
| RC 1213 rank-1 distance | 901 steps (state in Sprout Tower 3F) | `curriculum_state.rc_pool[1213]` |
| RC seeded success | 1213 1/9, flag 20 2/4, flag 39 7/17 | `curriculum_state.rc_stats` |
| RC distance gaps | gaps of 1024 or 1536 steps (missed slots) in every target's trajectories | `rc_pool[*].caps[*].rc_distance` |
| Archive | 1333 cells / 40 maps, final size first reached at episode 308 | `episode_archive_size` |
| Shaping sources (honest, last quarter) | `frontier_potential` −614, `resource_potential` −462 per episode | reward mix |
| Guard rails | flags 30 99.5%, 31 89.5%, 66 86.5%; entropy 0.95 (84% in band); EV 0.93 | health report |

## New measurements

### M1 — Battle ledger

One record per battle, carried in terminal info as `episode_event_counts["battles"]` and stored as
`episode_data["episode_battles"]` (one list per episode):

| Field | Meaning |
|---|---|
| `map` | (bank, num) where the battle started |
| `type` | 1 wild, 2 trainer (`battle_type` at start) |
| `trainer_class` | `other_trainer_class` at start (0 for wild) |
| `enemy_level` | enemy level from `battle_identity` at the first battle step that has one |
| `lead_level`, `top_level` | party slot 0 level and highest party level at the start |
| `hp_start`, `hp_end` | party HP fraction (`party_resources[0]`) at start and end |
| `able_start` | `party_resources[4]` at start |
| `ko` | enemy Pokémon knocked out during the battle |
| `outcome` | `whiteout`, `won` (trainer battle, at least one KO and no whiteout), `ko` (wild, enemy fainted), `caught`, `ended` (anything else: fled, ran, or the episode ended) |
| `steps` | env steps in battle |

The report gets a **Battles** section: per (map, type) counts, outcome shares, and mean HP/level at
the start. Trainer battles are broken out by `trainer_class` (Falkner is class 1), comparing winners
with losers on `top_level` and `hp_start`. That comparison is the evidence that decides I3.

### M2 — Map funnel view

`training_health_report.py --funnel BANK:NUM` prints the map's archive cells as a grid of honest
episode counts (and seeded counts with `--seeded`). It answers "where in this map do episodes stop"
without a new run. The report also prints the funnel automatically for the map of every current
RC target's rank-1 state, when that map is known.

### M3 — Segment-eval tool

`tools/segment_eval.py`: loads a checkpoint (weights, plus the visit archive so the observation
matches training) and runs N episodes **in parallel processes on CPU** from one or more save states,
with no gradient. For each episode it writes a JSON record: battle ledger, the cells visited per map,
flags fired with their steps, final map and cell, truncation cause, and steps. It also prints a
summary: per-state reach of each listed goal (flag or map), the funnel for a chosen map, and battle
outcomes.

Use: measure the current policy on a segment (here, from Violet Gym entry and pre-battle
states) in minutes rather than waiting for a 14-hour run. The same command before and after a change
gives a direct comparison.

**Baseline to take:** the v7 checkpoint, from the Violet Gym snapshots in
`Training Outputs/pre_falkner_v7/goexplore_snapshots/` (`*_b10_m7_*`, including
`pre_f1213`), 32 episodes, each capped at 4096 steps. Record: Falkner battle-start rate,
win rate, where in the gym episodes stop, and the trainer-battle outcomes on the way.

### M4 — Shaping-invariance test

A unit test (no emulator) that drives `Rewards._shape` / `_terminal_potential_refund` with a
chosen Φ sequence and checks that the **discounted** shaping return equals −Φ(s₀) on every
zero-bootstrap terminal (stagnation, battle stagnation, goal) and γᵀΦ(s_T) − Φ(s₀) on a budget
truncation. It also checks the potentials bypass `DomainRewardBalancer` (they are added after the
domain sums) and that `reward_clip` is not binding (`clip_adjustment` 0 in the v7 data).

- If it passes, the large negative episode totals are the expected **undiscounted** bookkeeping
  of an invariant shaping, not a living cost. The report will say so next to the two sources, and
  `docs/v6-run-issues` issue 4 is closed.
- If it fails, the failing term is fixed in I-level work before anything else.

### M5 — RC-ring health

A report section: for each RC target, the rank-1 `rc_distance` (median and max over its stored
trajectories), the largest gap between consecutive ranks, and the map of the rank-1 state. A
warning fires when the rank-1 median exceeds 2 × the configured interval, or when any gap exceeds
3 × the interval.

### M6 — World-exhausted verdict

The archive-growth section reports the episode at which the archive first reached its final size.
When the last quarter is flat **and** no honest discovery has appeared in that time, it prints
"world exhausted at episode N", alongside the existing plateau warning, which stays.

## Success criteria for the next full run (`pre_falkner_v8`)

Primary (the run's purpose):

1. **The goal-stop monitor latches** before the 4000-rollout cap (≥20 honest entries, ≥8 wins in
   the last 10 entered, ≥5 entries in the last 100 honest episodes).

Secondary (useful even if 1 fails):

2. Honest Falkner battle-start rate over the last 200 honest episodes ≥ 15% (v7: 8.5%).
3. Honest win rate over entered battles ≥ 50% (v7: 18%).
4. M5: rank-1 median `rc_distance` ≤ 128 steps for every target; RC seeded success for
   1213 ≥ 50% (v7: 1/9).

Guard rails (a breach is a regression whatever happens to 1–4):

- Honest flags 30 / 31 / 66 each ≥ 85% over the last 200 honest episodes.
- Base policy entropy inside its band on ≥ 75% of rollouts; no hard-KL rollbacks beyond v7's 5.
- No source's per-episode honest maximum orders of magnitude above `frontier` (the farm check).
- Honest unique-cells trend does not fall by more than 15% from its peak bucket to the last bucket
  (v7 fell 20%: 923 → 737).
- Pre-launch additions (02, I7–I9):
  - `party_depth` per-episode honest total stays small next to `frontier` and roughly flat over
    the run. Rising totals mean the party is being churned (catch/deposit loops); the rebaseline
    should stop that.
  - `rollout_aux_outcome_bal_acc` rises over the first few hundred rollouts. A flat value near
    1/k means the weighting is not reaching the rare classes.
  - Battle ledger: the share of trainer battles entered with low party HP (`hp_in`) falls over the
    run. This is the indirect sign that healing is being learned without a heal reward.

Because v8 starts from scratch, "v7" numbers above are the targets to beat, not a warm-start
baseline: the first ~300 rollouts re-learn the route to Violet.

## When to read what

- During the run: the progress bar, then the health report every ~500 rollouts.
- At the end: `stop_reason`, the goal-stop series, the Battles section, the funnel for (10, 7),
  and RC-ring health, in that order.
