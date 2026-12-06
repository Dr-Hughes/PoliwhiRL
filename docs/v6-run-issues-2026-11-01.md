# open_world_v6 — run issues and where to start diagnosing

> **Update 2026-12-06 (v8 plan):** issue 1 is closed: the 1333-cell plateau is the whole world
> reachable before the first badge (v7 stopped at the same 1333 over the same 40 maps; the report
> now prints a "world exhausted" verdict). Issue 4 is closed: `tests/test_shaping_invariance.py`
> shows the discounted shaping return is path-invariant through the real step path, so the
> −1,000-per-episode totals are undiscounted bookkeeping, not a living cost. See
> [`plans/v8-gym-funnel/04-progress-log.md`](plans/v8-gym-funnel/04-progress-log.md).

Snapshot taken 2026-11-01 11:45, about 9 h into the run.

- Config: `configs/stages/open_world_v6.json`, started 02:43 with `--erase true`.
- Code: commit `c894221` plus the uncommitted v6 work (`obs_layout.py`, `event_memory.py`, MemoryBlock).
- Progress: 395 episodes (253 honest, 142 seeded), rollout 2950.
- Outputs: `Training Outputs/open_world_v6/`.

To reproduce the numbers below:

```sh
uv run python tools/training_health_report.py "Training Outputs/open_world_v6/Checkpoints/info.pth"
```

Finer cuts come from `Results/metrics/training_metrics.json`. Split honest episodes (`seeded == false`) from seeded ones before reading any number.

## Summary

The policy has learned the early game reliably, and training is stable. It has found nothing new in about 250 episodes. Mid-run, honest coverage and the probe from the game start both regressed; coverage has partly recovered.

## What is working (don't break these)

- **Stable optimisation.** Base-policy entropy is 1.02 nats, inside the [0.6, 1.2] band on 82% of rollouts. Clip fraction is 0.08 and there were 0 replay rejections.
- **No reward farming.** In honest episodes, frontier reward rose from 137 to 330 per episode and is the main earner.
- **The critic fits well.** Explained variance is 0.95.
- **Wall bumps fell.** The share of walk presses that hit a wall dropped from 13.3% to 3.6%. v5 went from 12% to 23%.
- **Honest success rates, last 200 episodes:**

  | Milestone | Rate |
  |---|---|
  | Talked to Mom, Got Cyndaquil | 100% |
  | Got the Mystery Egg (flag 30) | 99.5% |
  | Gave Egg to Elm (31), Catching Tutorial Dude (65) | 80% |
  | Learned to catch (66) | 76.5% |
  | Got Flash (20) | 6% |
  | Beat Falkner (1213) | 1.5% (3 honest episodes ever) |

## Issues, most serious first

### 1. Exploration plateau

- The visit archive reached 1,333 cells by about episode 200 and is exactly flat since.
- The last new honest discovery was at episode 149.

### 2. Mid-run regression, partly recovered

Honest unique cells per episode, mean of about 21 honest episodes per group:

| Episodes | 0–21 | 51–89 | 123–158 | 193–229 | 267–297 | 299–329 | 330–365 | 366–400 |
|---|---|---|---|---|---|---|---|---|
| Cells | 86 | 437 | 749 | **829** | 620 | **591** | 664 | 759 |
| Maps | 5.2 | 18.1 | 34.7 | 34.8 | 25.8 | 24.0 | 25.3 | 32.6 |

The probe from the game start at rollout 2400 (about episode 320) fell with the dip:

- Gave Egg to Elm: 100% → 20%.
- Reached Violet City: 90% → 0%.

Elm's Lab is the most common honest stall map (14%), which matches v5's egg-return bimodality.

### 3. Episodes end early on the stagnation cutoff

- 87% of episodes end on the stagnation cutoff (`stagnation_truncation_steps` 3072); 12% end on the step budget.
- Mean honest episode length fell from about 40k to 21k steps.
- In `vec_env.py`, stagnation endings are zero-bootstrap terminals.

### 4. The shaping potentials pay about −1,050 per honest episode

- `frontier_potential` pays about −605 per honest episode and `resource_potential` about −444 (last quarter).
- `Rewards._shape` is `gamma*phi - prev`, with `_potential_gamma` matching `ppo_gamma` (0.999). At a constant Φ that is a drain of −(1−γ)Φ every step:
  - frontier Φ up to 25 → about −0.025 per step;
  - resource Φ up to 20 → about −0.02 per step.
- With about 25k steps per episode, that matches the observed totals.
- In theory this is policy-invariant: the discounted sum telescopes, and `_terminal_potential_refund` handles zero-bootstrap terminals. Invariance breaks if anything rescales these terms non-uniformly (domain balancer, reward scaler, clipping) or if the critic hasn't learned Φ.
- **Unverified hypothesis:** this works as a living cost, and stagnation terminals become a cheap way to stop paying it. That would fit the falling episode length.

### 5. Updates are cut short

- 45% of updates stop before 4 epochs on `ppo_target_kl` 0.02.
- 99.6% of updates exceed `ppo_max_grad_norm` 0.5 before clipping.
- Update size, not model capacity, is the binding constraint.

### 6. The outcome aux head is saturated

- `rollout_aux_outcome_acc` was 0.92 in the first eighth of rollouts and about 0.99 since.
- It is probably predicting a majority class ("moved"), so it adds little gradient.

### 7. Battle and whiteout are rising

- Honest battle reward rose from 16 to 57 per episode.
- Whiteout penalty went from −13 to −28.
- This may be pulling the policy toward fighting rather than travel.

## Where to start: diagnosis and deep dives, in order

### Step 1 — Is the potential shaping acting as a step penalty? (Issues 3 and 4)

This is the cheapest test with the most leverage.

1. Read `PoliwhiRL/environment/rewards.py`: `_shape`, `_terminal_potential_refund`, and where `_potential_gamma` is set. Confirm the refund fires on stagnation terminals.
2. Trace both potential terms through the domain balancer and the reward scaler (`DomainRewardBalancer`, `reward_scaler` in `info.pth`). If either term is rescaled differently from the others, invariance is broken. Note which domain each term is assigned to.
3. Unit test (no emulator), in the style of `tests/test_run_frontier_and_resources.py`:
   - Hold Φ constant for N steps, then end the episode by stagnation and by budget.
   - Assert that the discounted return of the shaping terms equals −Φ(s₀) after the refund.
   - Then repeat the check through the balancer and scaler path.
4. Data check in `training_metrics.json`:
   - Correlate per-episode `frontier_potential + resource_potential` with `episode_steps` and with `truncation_causes`.
   - Check whether stagnation-ended episodes are systematically ones with high Φ at the end.
5. If invariance is broken, the fix options are:
   - use γ=1 for the shaping (undiscounted Φ' − Φ), or
   - move the potentials out of any rescaled domain.

### Step 2 — Is the archive really flat, or not being updated? (Issue 1)

Exactly 1,333 for 200 episodes is suspicious enough to rule out a logging or update bug first.

1. In `PoliwhiRL/environment/visit_archive.py`, look for a size cap, a coarse cell key, or an add path gated on something (for example seeded episodes only, or a map whitelist).
2. Check that each worker's archive changes actually merge back into the canonical archive in `info.pth` (`vec_env.py` terminal-info `archive_size`).
3. Cross-check with an independent measure: count distinct cells across honest episodes per bucket with `tools/world_map.py`. If that set still grows, the archive is the bug. If not, the plateau is real.

### Step 3 — Why did the egg return regress around rollout 2400? (Issue 2)

1. Bucket honest episodes 230–400 by whether flag 31 fired. For the failures, look at `episode_final_map` and the final stagnation clock.
2. Replay the failing probe episodes, or drive the checkpoint from the post-egg state using `tools/llm_agent/drive.py` and the `live-env-testing` skill. Watch where it stalls in or around Elm's Lab.
3. Check what changed around episodes 260–330:
   - per-source reward shares, especially `battle`, `whiteout` and `new_map`;
   - RC (reverse-curriculum) targets: flags 39 and 66 became RC targets — when, and did seeding shift away from the egg path?
   - SIL buffer contents: is it imitating segments that skip the return to Elm?
4. Wait for the rollout 3200 probe. If flag 31 is back above 80%, the regression was transient and this step drops in priority.

### Step 4 — Update budget (Issue 5)

1. Use the Trust region section of the health report to check whether early stops cluster in time, for example around the dip.
2. Try a short A/B from the current checkpoint: `ppo_max_grad_norm` 0.5 → 1.0, or `ppo_target_kl` 0.02 → 0.03. Compare accepted epochs and honest coverage per env step.
3. Change one setting at a time.

### Step 5 — Outcome aux head (Issue 6)

1. Log the outcome-class distribution and per-class accuracy (`ppo_model_implementation.py`, around the `aux_outcome_acc` diag).
2. If the majority class is above 90%, switch to a balanced metric, or reweight the loss by inverse class frequency so the wall, door, NPC and battle outcomes carry the signal.

### Step 6 — Battle drift (Issue 7)

Lowest priority.

1. Plot honest `battle` and `whiteout` reward against honest coverage per bucket.
2. If battle reward rises while coverage falls, check the wild-versus-trainer battle caps in `reward_settings.json`.

## Health-report additions worth baking in

- A check that the archive has been exactly flat for N episodes, which may point to a bug rather than a plateau.
- The per-episode shaping-potential total against episode length and termination cause.
- Per-class aux outcome accuracy instead of overall accuracy.

## What not to change yet

- Model size: the critic fits well and updates are trust-region-limited.
- `episode_length`: most episodes end on stagnation, not the budget.
- Wait for the rollout 3200 probe before restarting. Steps 1–2 can be done offline against the live checkpoint without touching the run.
