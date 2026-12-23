# v9 — post-egg stage: price the ladder, warm-start, aim at Slowpoke Well

Written 2026-12-21 after the `post_falkner_v8` round-3 result
([`../v8-gym-funnel/07-battle-reward-fix.md`](../v8-gym-funnel/07-battle-reward-fix.md)).
Supersedes the "egg gate is stuck" reading of
[`../v8-gym-funnel/06-status-and-next.md`](../v8-gym-funnel/06-status-and-next.md).

## Decision: no architecture rewrite

`neon_feedback_and_plan.md` (an untracked 2026-12-08 audit) argued for a v9
model rewrite with a from-scratch retrain. It has been deleted. The audit's
own Phase-0 gate — "does `post_falkner_v8` clear flag 45?" — was answered yes
by a cheaper fix: honest egg reach went from 1.0% to 55% (93% in the last
bucket), entropy 1.038 mean, `approx_kl` 0.018–0.023, archive 1332 → 1552.
Every remaining blocker is config or seeding:

| # | Blocker | Evidence | Fix here |
|---|---|---|---|
| 1 | Nothing past the egg is priced | `story_milestones` in `post_falkner_v8.json:37-50` names only Falkner and Bugsy, both 5. 0% honest Route 32 PC / Union Cave / Azalea | priced ladder, this stage |
| 2 | The SIL demo path was dead | `sil_demo_fraction: 0.0` + `sil_demo_files: []` (`pre_falkner_v7.json:117`); `n_demo = 0` at `vec_ppo_agent.py:3141` | fraction 0.1 + one verified demo leg |
| 3 | RC cannot bootstrap past flag 45 | ring held one target (`rc=45@k2/15h55%`); `_bootstrap_rc_from_recordings` needs a recording that already reaches the target | honest Route 32 reach bootstraps the ring, via the priced ladder + demo |
| 4 | Same-run resume wiped the reward scaler | `reset_reward_scaler_on_load: true` (`curriculum_base.json:18`), honoured at `vec_ppo_agent.py:3937-3946` | set false |
| 5 | Forgetting | Sprout Tower 81% → 0% across buckets; Mr. Pokémon's 79% → 32% | watch it; demo legs cover the ladder |

## What this stage changes

`configs/stages/post_egg_v9.json`, extending `post_falkner_v8.json`:

- **Warm start** from `Training Outputs/post_falkner_v8/Checkpoints`
  (loader directory; `load_checkpoint: ""` so `warm_start_from` applies once and
  auto-resume takes over after that, `PoliwhiRL/PPO.py:97-111`).
  `warm_start_archive` and `checkpoint_story_rank_from` point at the same
  `info.pth`; `warm_start_curriculum: false` (ring rebuilt from recordings).
- **Priced ladder** (`story_milestones`), honest-only and competence-gated by
  the existing milestone path: egg 60, Route 32 PC 100, Union Cave 150,
  Route 33 150, Azalea 200, Kurt's House 50, Slowpoke Well 200, Slowpoke Well
  B2F 100, Cleared Slowpoke Well 200, Battled Bugsy 300, Beat Bugsy 200,
  Goldenrod 300. Values follow
  [`../../next-stage-training.md:393-410`](../../next-stage-training.md).
- **SIL alive**: `sil_demo_fraction: 0.1`, `sil_demo_files` globbing
  `Training Outputs/llm_demos/post_egg_v9/*.npz`.
- **Scaler kept on resume**: `reset_reward_scaler_on_load: false`.
- Everything else (geometry, `sequence_length: 32`, `mem_len: 256`,
  `battle_decay_coef: 1.0`, `num_envs: 20`, `ppo_update_frequency: 256`) is
  inherited unchanged — `tests/test_post_egg_v9_config.py` asserts that.

### The demo leg

`Training Outputs/llm_demos/post_egg_v9/post_egg_v9_01_route32_union_cave.npz`
(304 steps) is a verified deterministic walk recorded by
`tools/llm_agent/walk_leg.py` from `Training Outputs/drive/pf_egg.state`
(Violet PC, flag 45 already set):

    VIOLET_CITY → ROUTE_32 → ROUTE_32_POKECENTER_1F (nurse heal) → ROUTE_32 → UNION_CAVE_1F

The walker stops at Union Cave because the walker's naive battle policy
(mash `a`) loses the cave trainer; that fight is left to training. The demo
carries `target_flag: -1`, so it does not auto-retire — retire it by hand once
honest Route 32 reach is competent.

## Run 1 — stopped by hand at rollout 28

Launched 2026-12-21, killed at rollout 28 of 1200 (`train_r1.log`). Warm start,
archive carry (1552 cells) and the SIL demo leg (`[SIL] 9 demo segments in 1
legs`) all took; no gate was reached and no evidence was lost.

State at the stop, worth reading before a relaunch:

- `ent` 0.733 → 0.605 over 28 rollouts, `kl` 0.034, `clip` 7.2% — entropy is
the tightest of the G0 gates already (the warm-started policy is sharper than
the v8 run's 0.69 end).
- `rc=none` — the reverse-curriculum ring is empty: with no honest recording
  past flag 45 yet, there is nothing to bootstrap a target from. This is the
  expected startup transient, but it means G1 rests entirely on the priced
  ladder plus the demo leg until honest play fires a new map rung.
- The 2-rollout smoke-test checkpoint that had been written into
  `Training Outputs/post_egg_v9/Checkpoints/` was deleted, so a relaunch
  warm-starts from `post_falkner_v8` again rather than auto-resuming the
  smoke run (`PPO.py:97-111` only warm-starts when the run has no checkpoint).

Relaunch with the same command in `## Commands`.

## Gates

Measured honest-only with `tools/funnel_report.py` on the stage's `info.pth`
and `tools/training_health_report.py`. Check at rollout 600 and rollout 1200.

| Gate | Target | Where |
|---|---|---|
| G0 warm start held | honest egg ≥ 40%, entropy ≥ 0.6, `approx_kl` ≤ 0.03 | health report |
| G1 **the hurdle** | honest *Reached Route 32 Pokémon Centre* ≥ 40% | funnel |
| G2 Union Cave leg | honest Union Cave ≥ 30%, Route 33 ≥ 20%, Azalea ≥ 15% | funnel |
| G3 **Slowpoke Well done** | honest *Cleared Slowpoke Well* (flag 43) ≥ 10% and *Reached Slowpoke Well B2F* ≥ 10% | funnel |
| G4 Bugsy | honest *Beat Bugsy (Gym 2)* (flag 1214) ≥ 5% | funnel |
| G5 no farm | battle ≤ 15% of last-quarter honest reward | health report |
| G6 no forgetting | honest Sprout Tower ≥ 15%, Mr. Pokémon's ≥ 25%; base ladder from `start.state` keeps Elm's Lab and Starter at 100% | funnel, probe |

Stop / intervene if: entropy < 0.6 for more than 30 rollouts, `approx_kl`
> 0.04, honest egg falls below 25%, or a reward source other than the
milestones and exploration dominates.

## Commands

    uv run python -m pytest tests/test_post_egg_v9_config.py -q
    uv run python main.py --use_config configs/stages/post_egg_v9.json --add_rollouts 1200
    uv run python tools/funnel_report.py "Training Outputs/post_egg_v9/Checkpoints/info.pth" \
        --config configs/stages/post_egg_v9.json
    uv run python tools/training_health_report.py "Training Outputs/post_egg_v9/Checkpoints/info.pth"

Rebuild the demo leg with:

    uv run python -m tools.llm_agent.walk_leg \
        --config configs/stages/post_egg_v9.json \
        --state "Training Outputs/drive/pf_egg.state" \
        --goal VIOLET_CITY --goal ROUTE_32 --goal ROUTE_32_POKECENTER_1F \
        --goal ROUTE_32 --goal UNION_CAVE_1F \
        --stagnation-steps 20000 \
        --out "Training Outputs/llm_demos/post_egg_v9/post_egg_v9_01_route32_union_cave.npz"
