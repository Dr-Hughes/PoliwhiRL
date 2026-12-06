# 03 — Testing

Suite: `uv run python -m pytest tests -q` (no custom markers; emulator tests skip themselves when the
ROM or a state is absent). It was 836 tests in about 30 s on 2026-12-06. Formatting: the
pre-commit hooks (`uvx pre-commit run --files ...`; black + flake8 with `--ignore=E501,W503,E203`).
Under zsh, pass a file list held in a variable as `${=F}`, or every file is skipped.

## Per item

| Item | Unit tests (no emulator) | Emulator / integration | Acceptance |
|---|---|---|---|
| M1 ledger | `tests/test_battle_ledger.py`: synthetic `env_vars` sequences for a wild KO, a trainer win, a whiteout, a catch, a flee, a battle cut off by the episode end, the record cap, and reset between episodes | One emulator test: drive the env into a wild battle from `start.state`-derived play, or a saved battle state if one is available; check one record with plausible levels and HP; skip cleanly when the state is absent | Records match the hand-built sequences; the report's Battles section renders on a synthetic `info.pth` |
| M2 funnel | `tests/test_training_health_report.py`: grid rendering on a synthetic archive (holes, seeded vs honest) | — | Runs on the v7 `info.pth` for (10, 7) and shows the measured funnel |
| M3 segment eval | `tests/test_segment_eval.py`: summary aggregation over synthetic episode records (reach rates, funnel, battle outcomes); argument parsing | Run for real: 2 episodes × 256 steps from one Violet Gym snapshot on the v7 checkpoint (smoke), then the 32-episode baseline | JSON written; summary numbers consistent with the per-episode records |
| M4 shaping | `tests/test_shaping_invariance.py`: discounted shaping return equals −Φ(s₀) on zero-bootstrap terminals and γᵀΦ_T − Φ₀ on budget; potentials not domain-scaled | — | Pass, or a filed failure that blocks I1 |
| M5 RC health | report tests on a synthetic `rc_pool` (good ring, gappy ring) | — | On the v7 `info.pth` it warns, with 901 for 1213 |
| M6 exhausted | report tests: flat tail with silent discovery log → verdict; growing tail → none | — | On v7: "world exhausted at episode 308" |
| I1 ring | `tests/test_rc_ring.py`: (1) rank 1 is within base + deferral of the newest step; (2) after warm-up, consecutive-age ratios are ≤ 3; (3) nothing older than the horizon; (4) at most 2 per level; (5) deferral: a due slot during battle is saved at the next clean step. Plus `gym_env` buffering with a stub pyboy (linear and log modes) | Smoke run (below): M5 on the smoke `info.pth` shows rank-1 median ≤ 2 × 64 | All pass; existing RC tests (`test_rc_seed_manifests.py`, `test_goexplore.py`, `test_snapshot_seed_state.py`) still pass |
| I2 | competence-window test: a trainer-milestone rung fire counts as a recordable fire and can be picked as a weak rung | — | Only if adopted |
| I4 best_goal | `tests/test_goal_stop_monitor.py`: `goal_score` over a window; state round-trip includes the best score | Smoke run writes `Checkpoints/best_goal/` only when the score improves | Pass |
| I5 config | `tests/test_v7_configs.py` pattern: v8 merges, geometry equals v7, only the listed keys differ | — | Pass |

## Smoke training run

`pre_falkner_v8` with `num_rollouts` overridden to about 60, written to a scratch output directory
(`--output_base_dir` override, or a temporary config extending v8). Checks:

- the run starts and saves, and `info.pth` has `episode_battles` and `run_config` with the new RC keys;
- the health report runs end to end, including the Battles, RC-ring health and funnel sections;
- RC snapshots on disk have `rc_rank` 1 states with `rc_distance` ≤ 128, once a target has fired.
  Early flags (27/30) become targets within about 60 rollouts only if the competence window fills,
  so if none fire, the ring is checked through a direct `gym_env` emulator test instead.

## Before/after comparison with M3

After I1, the segment eval is re-run **on the v7 checkpoint** only as a regression check of the tool
(the policy is unchanged, so the numbers should match the baseline within noise). The real after
measurement is the v8 checkpoint from the same states, once the full run has trained.

## Full run

`uv run python main.py --config configs/stages/pre_falkner_v8.json` (exact launch command recorded
in the progress log). Judged with the criteria in 01-measurement.md.
