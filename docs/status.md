# Status

## pre_falkner_v7 finished; v8 planned (2026-12-06)

`pre_falkner_v7` ran its full 4000-rollout budget (561 episodes, 360 honest). The goal-stop
monitor did not latch (`stop_reason: completed`).

- **Early story is solid** (last 200 honest episodes): flag 30 99.5%, 31 89.5%, 66 86.5%.
- **The Falkner battle is the bottleneck:** 17 starts (8.5%) and 3 wins over the last 200 honest
  episodes. The criterion needed 20 starts and 8 wins in the last 10.
- **Training was stable:** entropy 0.95 nats (84% in band), explained variance 0.93, no farming.
- **The archive's 1333 cells is the whole world reachable before the first badge**, not a plateau
  bug (v6 stopped at the same 1333). It reached that size at episode 308.

What the v8 analysis found (details and numbers in
[`plans/v8-gym-funnel/`](plans/v8-gym-funnel/00-overview.md)):

1. **Violet Gym is a navigation funnel.** From inside the gym, the v7 policy leaves for the Ruins of
   Alph in 78% of episodes and starts the Falkner battle in 14%.
2. **Starting right outside the battle, it wins 45% of the battles it starts.** Party depth and HP at
   entry separate wins from losses; level does not.
3. **The reverse curriculum never practised the battle.** The RC ring dropped any slot that landed
   in a battle or script. The nearest Beat-Falkner start was 901 steps out, in Sprout Tower 3F, and
   every target had gaps of 1024–5632 steps.
4. **The shaping potentials' −1,000-per-episode totals are invariant bookkeeping, not a cost**
   (end-to-end test).

v8 (`configs/stages/pre_falkner_v8.json`) changes only the RC ring (log-spaced, 64-step base,
deferred slots) and adds priced trainer milestones (the Falkner battle start) as RC targets.

How to check a run: `uv run python tools/training_health_report.py <info.pth> --funnel 10:7`,
which now includes Battles, RC-ring health and a world-exhausted verdict. To measure a checkpoint on
one segment in minutes, use `tools/segment_eval.py`.

---

## open_world_v3 — first run to beat the gym (2026-10-29)

From scratch, launched 2026-10-28 21:22 from commit `789cdba`; training code
is unchanged since. By episode ~300 (~2,390 PPO updates), honest
(non-seeded) episodes have beaten **Falkner (flag 1213) 5 times** and got
**Flash (flag 20) 8 times**, with recordings under
`Training Outputs/open_world_v3/Runs/checkpoints/`. Over the 192-episode
honest window: flag 30 79%, 39 64%, 31 46%, 66 38%; 55 new-species
catches, and 66% of episodes win at least one trainer battle. Probes at
updates 800 / 1600 show flag 66 at 0.9 / 0.3. Improvement stopped around
episode 200, with policy entropy drifting 1.3 → ~1.65 under a fixed
`ppo_entropy_coef` of 0.02.

---

Earlier status (pre-v3), last updated 2026-10-27 20:00. Run: `Training Outputs/open_world/` (config
`configs/stages/open_world.json`), resumed at episode 1277, log
`training_run_20261027_140127.log`. Numbers below are honest (non-seeded)
episodes only; re-derive them before acting — the run is live.

> **Superseded for the next run.** This page describes the warm-started
> `open_world` run. The fresh `open_world_v2` run had reached, at episode
> 377, honest flag 30 63%, 31 8% and 66 1.5%. The next run,
> `open_world_v3`, is planned and launched from
> [`next-from-scratch-plan.md`](next-from-scratch-plan.md).

## What we want

Honest episodes from the true start that walk on to **Violet City (map 10:5)**
after "Learned To Catch" (flag 66), reliably — then Sprout Tower and Falkner.

## Where it is (episode ~1504)

- Starter choice settled (Cyndaquil 60/60 recent honest episodes).
- Flags 30 / 31 (200-ep window): 72% / 64%, up from 49% / 45.5% at the
  starter fix; latest 20-ep bucket 18/20 for flags 30–66, the best yet.
- Coverage ~16–19 maps / ~470–520 cells per honest episode.
- Route 31 (26:2): ~1 per 20 honest episodes; gate 2 and Violet 2 in the last 60.
- Entropy drifting up ~1.2 → ~1.5; KL ~0.015. Archive ~1500.

## The bottleneck

Nothing in the game blocks the trip after flag 66 (no item or flag needed).
Route 29 → Cherrygrove → north up Route 30 through a 1-tile gap at
(26:1, x 5, y 24–25) → west along Route 31 → gate 26:11 → Violet, ~250 tiles.
Everything before the gap is already walked that episode, so the coverage
reward is weak there. Time is not the limit: honest episodes that reach flag
66 (median step ~8k) keep going a median ~14.7k more steps, then 69/71 end
on the no-new-cell stagnation timeout without finding the gap. Violet is
4.5k–13k steps after the last story reward, and γ = 0.999 discounts a reward
that far ahead almost to nothing. Honest
episodes found the route (eps 670–712: Route 31 7/16, Violet 3 times) and
then lost it again.

## What we've tried (2026-10-25 → 27)

| Change | Result |
|---|---|
| Reward rebuild: balancer off, competence-gated checkpoints, species catch reward, self-imitation (SIL), reverse-curriculum starts | Flags 31/65/66 up to ~55%; SIL was inert until the MPS copy bug was fixed |
| Run-wide frontier decay | Reverted — zeroed the walk back to Elm and collapsed flag 31 to 0% |
| Practice starts: hysteresis (enter <60%, exit 80%) + map first-entries as targets | Route 31 and Violet became targets |
| Long-range "which way is unwalked" sense from ROM collision BFS | Points at the Route 30 gap on a real save state; no clear behaviour change yet |
| Route 31 / Violet entry reward (40, checkpoint-priced); practice starts only from the approach side; longer SIL lookback | Brief recovery (0 → ~12% Route 31), then lost to the flip below |
| Starter flags 27/28/29 priced and targeted as one checkpoint (`canonical_checkpoint`) | Worked: choice settled within ~60 eps, flags 30–66 recovered to ~65–90% per bucket. Priced per flag, the rarer starter paid full while the habitual one sat at the floor, so the choice flipped Cyndaquil ↔ Chikorita every ~500 eps and each flip cut flags 30–66 |

Next: find where the ~15k post-flag-66 steps go (recorded-episode frames
via `tools/world_map.py`) — circling Cherrygrove, walking back to Elm, or
reaching Route 30 and missing the gap.

Not tried: seeded episodes inheriting the visit history at capture,
honest/seeded split of event-novelty counts, feeding probe successes into
practice starts.

## What would show it is working

- Honest Route 31 entries climbing past ~25% per 25-episode bucket and
  staying there, rather than peaking and fading.
- Honest Violet entries in most buckets, then the probe ladder's
  "Reached Violet City" > 0 on the base (not just assisted) probe.
- Flags 31/65/66 and honest coverage holding while this happens.

Warning signs: the starter choice still swinging (flags 27/29 in the
health report's checkpoint table), honest coverage or Mr. Pokémon's House rate falling (an early
leg regressing), entropy running away, map-rung reward appearing in honest
episodes while honest coverage falls (a farm).

## How to test

```bash
uv run python tools/training_health_report.py "Training Outputs/open_world/Checkpoints/info.pth"
```

Read the "Competence / reverse curriculum" section: per-flag honest rates,
the RC rung lines, and "honest map-rung entries per 25 honest episodes" for
`map 26:2` (Route 31) and `map 10:5` (Violet). The live progress bar's
`rc=` field shows the same rates (`m26:2@k…h12%`). Unit tests:
`uv run python -m pytest tests -q`.
