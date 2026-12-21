# 07 — The battle-reward farm: fix and three-round result (2026-12-21)

Follow-up to [`06-status-and-next.md`](06-status-and-next.md). That note left
`post_falkner_v8` stopped with the egg gate (`flag 45`) at 0% honest and the
continuation probe at 0% on all 17 goals. This note records what was actually
wrong, the fix, and the run that cleared the gate.

## The problem: repeatable battle rewards

Every episode resets the emulator to the same save, so the same solved trainer
battles are available again every episode. The battle engagement/win rewards
decayed per `(map, battle_type)`, but:

1. `start_new_episode()` reset the decay counters every episode, and
2. `PyBoyEnvironment.reset()` recreates `Rewards` every episode
   (`PoliwhiRL/environment/gym_env.py:1279`), so any counter owned by `Rewards`
   was wiped regardless.

Measured in the original `post_falkner_v8` (273 episodes):

- `battle` was **60.6%** of last-quarter honest reward; dozens of episodes sat at
  the `trainer_battle_reward_episode_cap` (100.18/ep).
- Every episode re-fought the **identical** trainer circuit (ledger: ep -1, -2, -3
  each 6 trainer battles, all won, same maps `(3,3)×4, (3,1)×1, (3,2)×1`), with
  ~5–11 trainer wins per episode.
- Honest coverage collapsed 496 → 263 cells while the archive stayed flat at
  1332 and flag 45 honest rate was 1.0%.

## The fix

**Code — run-wide decay state**

- `PoliwhiRL/environment/rewards.py:150` — `Rewards(..., battle_decay=None)`.
- `rewards.py:849-853` — `_battle_engaged_maps` / `_battle_won_maps` alias the
  env-owned dict; the reset in `start_new_episode()` is gone.
- `PoliwhiRL/environment/gym_env.py:302` — `PyBoyEnvironment` owns
  `self._battle_decay = {"engaged": {}, "won": {}}` across resets and
  `gym_env.py:1283` passes it into every `Rewards` instance (same pattern as
  `visit_archive`).
- Tests: `tests/test_battle_and_milestone_rewards.py:311` (same-instance
  persistence) and `:333` (a recreated `Rewards` sharing the dict).

**Config — `configs/stages/post_falkner_v8.json`**

- Explicit geometry pinned so the run is not a silently different model:
  `num_envs 20`, `ppo_update_frequency 256`, `sequence_length 32`,
  `ppo_minibatch_size 16`, `ppo_max_grad_norm 0.5`, `ppo_gae_lambda 0.98`,
  `ppo_epochs 4`, `ppo_learning_rate 1e-4`, `ppo_target_kl 0.02`,
  `ppo_hard_kl 0.06`, `mem_len 256`, `map_id_dropout 0.25`, `d_model 128`,
  `d_ram 128`, `n_heads 4`, `num_layers 2`, `ram_hidden_dim 128`,
  `aux_outcome_coef 0.1`.
- The pre-Falkner "+first trainer battle/win" bonuses zeroed
  (`first_trainer_battle_reward`, `_seeded_reward`, `_win_reward`,
  `_win_seeded_reward` = 0.0): their honest floors kept re-firing at 4.0 + 7.5 =
  11.5/ep in a stage where the first trainer battle is long past.
- `battle_decay_coef` 0.2 → 1.0: a repeat engagement pays `1/(1+n)`, so a repeat
  circuit dies within a handful of episodes while genuinely new fights pay full.

## Three rounds (each a fresh `post_falkner_v8` from
`pre_falkner_v8/Checkpoints/best_goal`)

| Round | Change | 2 h outcome |
|---|---|---|
| 1 | decay reset removed from `start_new_episode` only | inert — `Rewards` recreated per reset; battle flat 81.8/ep, honest coverage collapsed 637 → 107 cells |
| 2 | decay state moved to the env | worked partially — battle 81.8 → ~20/ep, coverage ~400–460 cells for ~700 rollouts, base probe Mr. Pokémon 30% → 70% (start ladder); from ep ~174 re-collapsed into the Sprout Tower circuit (5 maps, ~100 cells); continuation probe still 0% |
| 3 | trainer floors zeroed + `battle_decay_coef` 1.0 | **gate cleared** (below) |

Round 2's residual was traced by simulating the real `Rewards` with the observed
battle counts (95 wild + 6 trainer battles / 13 KOs per episode): decay works but
is harmonic (`1/n`), and the two floors added a flat 11.5/ep, leaving ~15–20/ep
for the Sprout Tower loop against ~4–6/ep for exploration — still the best local
optimum.

## Round 3 result (1200 rollouts, 250 episodes, 4 h 53 m incl. probe)

| measure | round 3 | original `post_falkner_v8` |
|---|---|---|
| Honest flag 45 (Togepi Egg From Elm's Aide) | **54.7%** (93 fires / 170 honest eps) | 1.0% |
| Continuation probe @800 (from `post_falkner.state`) | **75% base / 100% assisted** | 0% all 17 goals |
| Base ladder @800 (from `start.state`) | Elm's Lab 100%, Starter 100%, Mr. Pokémon 10% | 100%, 100%, 30% |
| RC flag 45 seeded success | 24/25 at rank 2 | — |
| Honest coverage, 8 buckets (cells) | [315, 492, 622, 565, 466, 489, 408, 360] | 496 → 263 |
| Honest coverage mean / last-100 cells | 439 / 413 | 361 / 281 |
| Archive | 1332 → 1552 (+220 cells, 44 maps) | 1332 flat |
| Honest reward mix, last quarter | story 45.5%, coverage 26.9%, catching 19.0%, **battle 4.2%**, level 3.4% | battle 60.6%, coverage 20.0% |
| Entropy / KL / clip | 1.038 mean (86% in band) / 0.0227 / 0.081 | 1.047 / 0.023 / 0.070 |
| Honest pokedex_owned max / catches | 6 / 194 (174 new species) | 5 / 236 over 200 eps |
| Last 10 honest episodes | all fired flag 45; 308–583 cells | — |

Frontier pool 20 snapshots, 9 on Route 32 — the next rung is seeded.

## What is still open

1. **Entropy drifting low**: mean 1.038 but the last 10 readings were 0.65–0.82
   (band 0.6–1.2), final 0.69. If it crosses 0.6 the per-state entropy floor /
   behaviour-temperature floor is the next lever.
2. **Pre-Falkner ladder forgetting**: base probe Mr. Pokémon's House 70% (round 2)
   → 10% (round 3) as the policy specialises on post-Falkner; Elm's Lab/Starter
   stayed 100%. If the from-scratch ladder must hold, mix in from-start episodes
   or SIL demo legs.
3. **Next rungs**: everything after the egg (Route 32, Union Cave, Azalea, Bugsy)
   is still 0%. Target them in the next stage and rebuild the RC ring there.
4. **Probe cost**: the rollout-800 probe cost ~1 h of the 4 h 53 m session;
   offloading probes or trimming the assisted pass is the largest remaining
   throughput lever (~2.7 s/rollout update, ~0.65 s emulation, the rest lock-step
   worker wait and per-step Python).

## How to reproduce / check

```bash
python -m pytest tests/test_battle_and_milestone_rewards.py -q
python -u main.py --use_config configs/stages/post_falkner_v8.json --add_rollouts 1200
python tools/training_health_report.py \
  "Training Outputs/post_falkner_v8/Checkpoints/info.pth" \
  --model-path "Training Outputs/post_falkner_v8/Checkpoints/actor_critic.pth"
```

Read the health report's "Competence / reverse curriculum" (flag 45 honest rate,
RC seeded success), "Reward mix" (battle share should be single-digit) and
"Honest coverage trend".
