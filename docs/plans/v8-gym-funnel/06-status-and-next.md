# 06 — Status at stop (2026-12-07) and what is next

The `post_falkner_v8` run was stopped by hand on 2026-12-07 at about 11:10. This note records
where things stand and what to do next. The step-by-step record is in `04-progress-log.md`; the
run design is in `05-post-falkner-run.md`.

## Where the run is

- **Output:** `Training Outputs/post_falkner_v8/`. The last checkpoint saved at 11:08, about
  rollout 1,250 of 8,000 and episode 285.
- **Logs:** each segment has its own log: `train_part1.log` to `train_part4.log`, then
  `train.log`.
- **Backup:** `Checkpoints/info.pre_rc8.pth` is the checkpoint from before the coarse flag-45 RC
  ring was removed.
- **Earlier attempts:** `Training Outputs/post_falkner_v8_attempt1/` and `_attempt2/` are kept.
- **Resume:** `uv run python main.py --use_config configs/stages/post_falkner_v8.json` resumes
  automatically from the checkpoint.

**Result: the policy has not passed the first beat after Falkner.**
- **Continuation probe** (from `post_falkner.state`, rollout 800): 0% on all 17 goals. Before
  this run, v8's `best_goal` got the Togepi egg 3% of the time.
- **Honest episodes:** flag fires are 0. Most episodes walk out of Violet and back east through
  Route 31 and Route 30, or into Sprout Tower.
- **Forgetting:** the ladder probe from `start.state` fell to 0% for giving the egg to Elm, and
  30% for Mr. Pokémon. v8 had 100% on both.
- **Optimisation is healthy:** KL is small, explained variance is 0.95, and there are no
  rollbacks. But mean entropy has drifted down: 1.04, then 0.94, then 0.78.

## What was found and fixed (all general mechanisms)

| # | Problem | Fix | Commit |
|---|---|---|---|
| 1 | Flags that come before the start (Flash, Route 30 berry) paid again from a post-Falkner save | Behind-start checkpoints from the empirical story order of the source run (`checkpoint_story_rank_from`) | 7d2205c |
| 2 | Fix 1 was inert: the burst detector set the flag baseline first | Shared `_seed_flag_baseline` | bad99d6 |
| 3 | Per-episode coverage paid for re-sweeping the large, known east | `frontier_lifelong_decay: true` (no floor) | d4c7d25 |
| 4 | RC targeted the egg (45) with an empty pool: rings are only kept for flags that are already targets | `_bootstrap_rc_from_recordings`: replay the first-honest recording to rebuild the ring | e5763b0 |
| 5 | Nearest RC start was 57 steps before the fire | `reverse_curriculum_interval` 64 → 8: rank 1 is 9 steps away, facing the aide | 99ecbcd |
| 6 | The policy never presses A at the aide (`a` 0.003, `down` 0.992) | The bootstrap also adds the recording's last 256 steps as a SIL demo leg | ebdf299 |

**What the egg gate is** (checked by hand with `tools.llm_agent.drive`):
- Elm phones as soon as the player leaves the gym.
- The aide stands at (4,3) in the Violet Pokémon Centre (map 10:10) and does nothing on entry.
- To get the egg, stand at (4,4) facing up, or at (3,3) facing right, press A and accept.
- That pays `checkpoint_honest` 60. The reward and flag path works.

## The open problem: the aide state has collapsed to "walk out"

The last reading was taken after about 150 rollouts with the SIL demo loaded. The policy was run
from the rank-1 RC state: standing at (3,3), facing the aide, where one A gets the egg.

- `down` has probability 0.999 and `a` about 0.000. It was 0.992 and 0.003 before the demo.
- RC on flag 45: 9 episodes, 0 successes. Still at rank 1.

**Why each fix is not enough:**
- **Seeded starts** cannot teach an action the policy never samples.
- **The SIL demo** has not moved it in about 150 rollouts. It is not yet checked whether demo
  segments are actually being sampled, or whether their `(R − V)+` is positive. Check this before
  anything else.

## What is next, in order

1. **Verify the SIL demo path** before changing anything else.
   - Log `_last_sil_diag` per rollout: demo items per batch, mean `(R − V)+` on demo items, and
     the loss on them.
   - If the advantage is 0 (the critic already predicts the demo return, or the scaled returns
     are tiny), the demo cannot act. Fix the scaling, or use a behaviour-cloning term on demo
     items instead of `(R − V)+`.
2. **Exploration at practice starts** (general).
   - The stuck-temperature behaviour policy only rises with the stagnation clock, which is about
     0 at an RC start.
   - Add a temperature (or an ε floor) for the first N steps of an RC-seeded episode. This is
     off-policy, but the behaviour/base KL machinery already handles it.
   - With `a` at 0.000, nothing else can find the action.
3. **Short RC episodes.**
   - An RC episode runs until stagnation, often 10,000–40,000 steps, for one try at the goal.
   - Cap RC episodes at a small multiple of the start's `rc_distance` (with a floor), so a
     rollout gives dozens of tries instead of about one.
   - This is the Salimans & Chen setup that RC is based on.
4. **Per-state entropy collapse.**
   - The mean entropy (0.78 and falling) is in band, but individual states are deterministic.
   - Consider an entropy bonus weighted toward low-entropy states, or a KL floor toward uniform,
     rather than relying on the mean-entropy controller.
5. **Forgetting from `start.state`.**
   - Mix a share of `start.state` starts back in (the 05 plan names this option), or keep v8's
     ladder legs as SIL demos.
   - Decide after the egg moves, since it changes the honest metric.
6. **Only then the rest of the ladder**: the Route 32 Pokémon Centre, Union Cave, Azalea, Slowpoke
   Well, Bugsy. None of it has been reached in honest play yet, so there is no evidence about
   those gates.

## Useful tools and scripts from this session

- Funnel and stall groups:
  `uv run python tools/funnel_report.py "Training Outputs/post_falkner_v8/Checkpoints/info.pth" --config configs/stages/post_falkner_v8.json`
  It includes a "Behind-start checkpoint fires (unpaid)" section.
- Health: `uv run python tools/training_health_report.py "<run>/Checkpoints/info.pth"`.
- Live play from any save: `uv run python -m tools.llm_agent.drive STATE [buttons] --out NAME`.
- **Policy probabilities at a state.** The session's scratch script loaded the run's config and
  `actor_critic.pth`, reset the env onto an RC state, and printed `model.actor_critic` output
  through `_normalise_base_policy` and `_behaviour_policy`. It is worth turning into
  `tools/policy_at_state.py`. That makes next step 1's check, and the aide reading, one command.
