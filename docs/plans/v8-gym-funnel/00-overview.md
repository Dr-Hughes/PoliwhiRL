# v8 plan: the Violet Gym funnel — overview

Written 2026-12-06 from the `pre_falkner_v7` result. Branch: `v7-falkner-split`
(work lands here; a merge to `main` is a separate decision).

| Doc | What it covers |
|---|---|
| [01-measurement.md](01-measurement.md) | Baselines, the new measurements, and the success / guard-rail criteria for the next run |
| [02-implementation.md](02-implementation.md) | The work items, their design, and the ones deliberately dropped |
| [03-testing.md](03-testing.md) | How each item is tested: unit, emulator, smoke run, full run |
| [04-progress-log.md](04-progress-log.md) | Dated log of what was done, what was measured, and what changed in the plan |
| [05-post-falkner-run.md](05-post-falkner-run.md) | The follow-on run: post-Falkner start, Slowpoke Well and beyond, stall instrumentation |

## Where we start

`pre_falkner_v7` ran its full 4000-rollout budget (561 episodes, 360 honest) and the goal-stop
monitor did not latch (`stop_reason: completed`). Over the last 200 honest episodes it entered the
Falkner battle **17 times (8.5%)** and won **3 (18% of entries)**. The criterion needed 20 entries
and 8 wins in the last 10.

Three findings from the v7 data change the diagnosis made in the first summary:

1. **The gym is a navigation and survival funnel, not a "won't talk" problem.** Honest
   episode counts per Violet Gym archive cell (2x2 tiles; the entrance is at the bottom):
   the entrance row gets about 191, the middle column 32, the top rows about 18, and Falkner's row
   about 5. Episodes enter the gym and are lost on the way up, among the gym trainers.
2. **Reverse-curriculum starts are far from the targets they are meant to practise.** The RC
   ring saves a state only when `steps % reverse_curriculum_interval == 0`, and **drops** that slot
   when the step lands in a battle or a script (`gym_env._maybe_buffer_rc_state`). For flag 1213
   (Beat Falkner) the closest stored start is 901 steps before the win, in Sprout Tower 3F, and
   the next is 1925 (one slot missed). Seeded success from that "closest" start: 1/9. Every RC target
   shows the same gaps of 1024 or 1536 steps, and they are worst in the segments packed with battles
   and dialogue, which are exactly the ones RC exists to practise.
3. **The visit archive's 1333 cells is all of the reachable world, not a bug.** Both v6 and v7
   stop at exactly 1333 cells over the same 40 maps. Route 32 is 16 cells (the gate) and Dark Cave
   needs Flash. A flat archive is a reason to hand over to the next stage, not evidence of a broken
   update path.

## The approach

Measure before changing anything, change general mechanisms rather than Falkner-specific ones
(the project rule), and keep one main intervention per run so the result can be attributed.

- **Measure** (01): a per-battle ledger, a per-map funnel view, a tool that runs a checkpoint
  from saved states, an RC-ring health check, a shaping-invariance test, and a "world exhausted"
  verdict in the health report.
- **Implement** (02): fix the RC ring (defer dropped slots instead of skipping them, and space the
  stored states logarithmically, so rank 1 sits within about 64 steps of the target and each
  promotion roughly doubles the distance). Add a best-goal checkpoint for the hand-over. Two
  further items depend on what the measurements show: priced trainer milestones as RC targets,
  and a battle-survival change.
- **Test** (03): unit tests with no emulator for every new class, emulator tests where RAM is
  involved, a baseline and an after measurement with the segment-eval tool on the v7 checkpoint,
  a smoke training run, then a full run against the criteria in 01.

## Order of work

| Step | Item | Gate to move on |
|---|---|---|
| 1 | M4 shaping-invariance test | Test written; verdict recorded |
| 2 | M1 battle ledger, M2 funnel view, M5 RC-ring health, M6 world-exhausted verdict | Unit tests pass; the report runs on the v7 `info.pth` |
| 3 | M3 segment-eval tool + **baseline** on the v7 checkpoint from Violet Gym states | Baseline numbers in the progress log |
| 4 | I1 RC ring fix | Unit + emulator tests pass; the M5 check shows rank-1 distance at or under the target in a smoke run |
| 5 | Decide I2 / I3 from the step-3 baseline | Decision recorded in the progress log |
| 6 | I4 best-goal checkpoint, I5 v8 config | Config tests pass; smoke run writes every expected artefact key |
| 7 | Full suite, docs (`status.md`), commit | Fast suite green |
| 8 | Full `pre_falkner_v8` run (about 14 h) | Judged against 01's criteria |
