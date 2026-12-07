# 04 — Progress log

Newest entries at the bottom. Each entry says what was done, how it was tested, and what was
measured. Plan changes are recorded here, not silently edited into 01–03.

## 2026-12-06 — Plan written

- Read the v7 run (`Training Outputs/pre_falkner_v7`, 4000 rollouts, `stop_reason: completed`).
- Found the gym funnel (entrance ≈191 → Falkner row ≈5 honest episodes per cell), the RC ring's
  dropped-slot defect (1213 rank 1 at 901 steps), and the fact that the 1333-cell archive is the
  whole reachable world.
- Dropped the talk-novelty and stagnation-reset ideas from the first summary (reasons in 02).

## 2026-12-06 — Step 1: M4 shaping invariance — PASS

- `tests/test_shaping_invariance.py` (4 tests) drives `Rewards.calculate_reward` with the domain
  balancer on and the stagnation watchdog ending the episode. Discounted shaping return =
  −γΦ(first observation) on any path; budget truncation = γᵀΦ_T − γΦ₁; potentials are identical
  with the balancer on and off.
- One intended exception, now pinned by a test: `resource_potential` withholds the whiteout heal
  (the faint stays a cost).
- Verdict: the −1,076 per honest episode is the undiscounted bookkeeping of invariant shaping, not a
  living cost. v6-run-issues issue 4 is closed. No code change.

## 2026-12-06 — Step 2: M1 / M2 / M5 / M6 — done

- M1: `PoliwhiRL/environment/battle_ledger.py`, wired into `Rewards` (observe after the per-step
  diagnostics; exported as `episode_event_counts["battles"]`), stored as
  `episode_data["episode_battles"]` (in `info.pth`, not in `training_metrics.json`, whose key list
  is explicit). 7 unit tests, including one through `Rewards`.
- M2/M5/M6 in `training_health_report.py`: `--funnel BANK:NUM [--seeded]`, an RC-ring health section,
  and a world-exhausted verdict. `run_config` now records the RC ring mode, interval and horizon.
  5 new report tests (110 total in the file).
- On the v7 `info.pth`:
  - RC-ring health warns on dropped slots for flags 20 (a 5632-step gap), 31, 65, 66 and 1213. Rank-1
    medians: 1213 = 901, 65 = 764, 20 = 842.
  - "WORLD EXHAUSTED at episode 308".
  - The (10, 7) funnel reproduces the plan's numbers.
- Plan change: the M5 warning rule was replaced (see 01) because the draft rule did not fire on v7's
  901-step case.

## 2026-12-06 — Step 3: M3 segment-eval tool + baselines

- `tools/segment_eval.py`: parallel CPU episodes from save states, checkpoint archive loaded,
  assisted behaviour policy. A 2-episode × 256-step smoke run worked (about 3 s per episode).
- **Baseline A — from inside Violet Gym** (all 30 `*_b10_m7_*` v7 snapshots, 64 episodes × 4096
  steps; `Training Outputs/_analysis/v8/baseline_gym.json`):
  - Falkner battle started 9/64 (14%), won 2/64 (3%).
  - **Left for the Ruins of Alph inner chamber in 50/64 (78%)**; Route 36 55/64 (86%).
  - Every episode ran to the 4096-step cap (no stagnation ending: the Ruins keep paying coverage).
  - Falkner battles: 7 of 9 whiteouts. Three losses began at 9–12% party HP; the two wins at 84–88%.
  - Wild battles: about 95% "ended" (fled). Gym trainers (class 56 in Sprout Tower) are won 52/63.
- **Baseline B — from the three `pre_f1213` states** (30 episodes × 3072 steps;
  `baseline_prebattle.json`):
  - Battle started 22/30 (73%; 27% walk away from the leader), won 10/30 (33%), **10/22 of started
    battles won (45%)**.
  - Wins: median 142 steps, 2 KOs. Losses: median 391 steps, 0.75 KOs.
  - By state: the four-able-Pokémon state (hp 0.88) wins 7/10. The single-able-Pokémon state
    (hp 0.84) wins 2 of 8 battles started. The hp 0.45 state wins 1 of 4.
  - Lead level 13–14 in wins and losses alike.
- **Decisions:**
  - **I2 adopted.** Most gym episodes are lost before the battle starts (78% walk off to the Ruins,
    and 27% walk away even from the pre-battle state), so priced trainer milestones (the battle-start
    rung 524289) become RC targets.
  - **I3 deferred.** Level does not separate wins from losses, so option (b) (price top level) has no
    support. Party depth and HP at entry do separate them, but the general lever to try first is
    practice: v7 never seeded the battle (its nearest 1213 start was 901 steps away in Sprout Tower).
    Revisit with v8's ledger if honest entered-battle wins stay under 50% while RC rank-1 success on
    1213 is at least 50%.
- **New finding, not acted on in v8:** the Ruins of Alph pull (130 cells of per-episode coverage on
  one map) outbids the gym even from inside it. A general fix (for example, coverage decay keyed on
  map-level honest visits) would change the reward economy, so it is held for a separate run to
  keep v8 attributable. Logged as a v9 candidate.

## 2026-12-06 — Step 4: I1 RC ring — done

- `PoliwhiRL/environment/rc_ring.py`: `LinearRing` (the pre-v8 deque) and `LogSpacedRing` (at most 2
  states per age level, youngest and oldest kept, horizon-bounded), plus `make_ring(config)`.
- `gym_env._maybe_buffer_rc_state`: a due slot that lands in a battle or script is **deferred** to the
  next clean step (always on; it was a bug).
- Simulated at base 64 / horizon 8192, the ring holds ages 0, 64, 128, 192, 256, 320, 512, 704, 1088,
  1472, 2240, 3008, 4544, 6080. That is 14 states (≈2.7 MB per env), with consecutive ranks at most
  2× apart.
- `tests/test_rc_ring.py` (12): rank 1 newest, ≤2× spacing after warm-up, horizon and size bounds,
  ≤2 states per level, irregular offers, deferral through the real `gym_env` method, and a
  Falkner-like tail where rank 1 lands at the last clean step before a 390-step battle. Existing RC,
  Go-Explore and seeding tests still pass.

## 2026-12-06 — Step 5: I2 priced trainer milestones as RC rungs — done (adopted, see step 3)

- `Rewards.milestone_fires()` reports priced trainer rungs on their fire step, kept out of
  `checkpoint_fires()` so the flag-only consumers are unchanged.
- `gym_env` captures the ring on those fires (`reverse_curriculum_milestone_rungs`).
- The agent counts honest fires of priced trainer rungs in the competence window and judges RC
  success on `milestone_fire_steps`.
- `tests/test_rc_milestone_rungs.py` (6): fire-step reporting, unpriced classes ignored, rung chosen
  as a weak target only when enabled, capture through the real method.

## 2026-12-06 — Step 6: I4 best-goal checkpoint, I5 v8 config — done

- `GoalStopMonitor.goal_score()` = honest wins per reach window. `take_best_goal()` (full window,
  strict improvement) and its state are persisted. The agent saves `Checkpoints/best_goal/` the
  rollout the score improves. 4 new monitor tests (17 in the file).
- `configs/stages/pre_falkner_v8.json` extends v7. `tests/test_v8_config.py` (4) asserts that the only
  differences are the planned keys plus the output paths derived from them.
- `tests/test_battle_and_milestone_rewards.py::test_zero_by_default` updated for the new `battles`
  key in the event counts.
- Full suite: **836 passed**.

## 2026-12-06 — Step 7 (docs)

- `docs/status.md` rewritten around v7's result and this plan; plan added to `docs/README.md`;
  v6-run-issues issues 1 and 4 closed; `docs/operations/tooling.md` covers `segment_eval.py` and
  the new report sections.

## 2026-12-06 — Smoke training run (60 rollouts, warm start from a copy of v7)

- Setup: `Training Outputs/_smoke_v8/` is a copy of v7's `Checkpoints/` and `goexplore_snapshots/`
  with every path in `info.pth` rewritten, so pool pruning cannot touch the v7 directory. Command:
  `uv run python main.py --use_config configs/stages/pre_falkner_v8.json --output_base_dir
  "./Training Outputs/_smoke_v8/" --add_rollouts 60`. Exit 0; no errors in the log.
- `run_config` records `reverse_curriculum_ring: log`, interval 64, horizon 8192.
- **New RC captures are log-spaced, with rank 1 next to the fire.** Flag 39 trajectories (rc_distance,
  rank 1 →): `[11, 75, 139, 203, 267, 395, 646, 971]`, `[66, 132, 196, 260, 324, 444, 580]`,
  `[27, 91, 155, 219, 283, 517, 667]`. Rank-1 median 27 against v7's 251, which meets the ≤128
  criterion. The other targets' pools are still v7 trajectories (no new honest fire in 60 rollouts).
- The battle ledger populates in real training: 335 honest battles over 4 episodes. Trainer-battle
  losses show the low-HP entry seen in the segment eval (Sprout Tower class 56: winners hp_in 0.46,
  losers 0.17).
- Not exercised: the Falkner battle-start rung as a target. The restored v7 competence window
  predates I2, so the rung needs new honest fires to get a rate. A fresh v8 run builds it from
  episode 0, and the unit tests cover the selection.
- **Bug found and fixed:** on a run resumed from a pre-ledger checkpoint, `episode_battles` is shorter
  than `episode_seeded`, and the report paired them from the start. It now aligns from the end
  (test added). Suite: 837 passed.

## 2026-12-06 — Pre-launch additions (owner request: catching, healing, switching, levelling; architecture review)

- An architecture review by a subagent recommended no rewrite. Adopted: a battle observation block
  and class-balanced aux loss. Deferred to an A/B run: attention pooling for event memory.
- **I7 party depth** (`tests/test_party_depth.py`, 7 tests). `RAM.get_party_live_levels` excludes
  eggs.
- **I8 battle block** (`tests/test_battle_block.py`, 10 tests: synthetic RAM plus ROM type-chart
  spot checks).
  - Live check from three v7 `pre_f1213` snapshots driven into the Falkner battle (trainer
    class 1, Pidgey, types Normal/Flying):
    - Cyndaquil Lv13 reads Tackle power 0.29 and Ember power 0.33 with STAB. Both are ×1
      against Normal/Flying, so the effectiveness is 0.
    - In one snapshot both leads had fainted. Ledyba was flagged active in slot 2, with slots 0/1
      fainted.
    - The healing-item count read 2 and 1.
  - Cost: 6 µs per read against about 12 ms per env step.
- **I9 aux balance** (`tests/test_aux_outcome_balance.py`); new series `rollout_aux_outcome_bal_acc`.
- The observation grew by 58 scalars, adding 7,424 params to the RAM encoder's first layer
  (`test_tile_cnn` pin updated). **v8 trains from scratch.** A v7 checkpoint no longer loads
  on this code, so any v7 segment-eval re-run needs commit `488b1f1`.
- Catching / healing / switching decisions are recorded in 02-implementation ("Considered and not
  adopted").
- Full suite: **857 passed**.

## 2026-12-06 — Full run launched

- Commit `804d0c4`. Command: `nohup uv run python main.py --use_config configs/stages/pre_falkner_v8.json
  > "Training Outputs/pre_falkner_v8/train.log" 2>&1 &` (PID in `train.pid`). From scratch
  (`start.state`); 4000-rollout cap; about 6.9 s/rollout, roughly 7.5 h.
- The first 50 rollouts are healthy: entropy 1.95 → 1.82, KL ≤ 0.012, clip ≤ 3.4%, and the first
  honest "Talked To Mom" at 258 steps.
- Judge with `tools/training_health_report.py --funnel` and the criteria in 01-measurement.md.

## 2026-12-06 — Behaviour metrics added; run resumed at rollout 500

- Commit `750c537`: `behaviour_tracker.py` → `episode_behaviour`, `tools/behaviour_metrics.py`, and
  `docs/operations/behaviour-metrics.md` (every metric, definition, source).
- The run was stopped right after the rollout-500 save and resumed on the new code with
  `--add_rollouts 3500`, so the total stays 4000. `--add_rollouts` counts per session; a bare resume
  would have run 4000 more. The domain balancer state carried over. The old log is
  `train_part1.log`. `episode_behaviour` starts at episode 65; the tool aligns it from the end.
- Behaviour read at rollout 327, from existing series, honest episodes:
  - wild flee rate 0.97 → 0.99 across buckets, 1.2% of wild battles KO'd, 0 catches;
  - no level gains, and `top2_level` 0 (single-Pokémon party);
  - in the last buckets `top1_level` fell 5 → 2.5 and `pokedex_owned` 1 → 0.5: some honest
    episodes now stall before getting a starter (deepest flag 26/1735, Route 29 stalls).
  - Watch both at the next check.

## 2026-12-06 — Check at rollout 650; resume bug fixed (`5fcdee3`)

- **Bug:** `load_model` dropped every `episode_data` series not in its restore template. That is
  everything created with `setdefault`: battles, behaviour, whiteouts, heals, wall bumps, walk
  presses, level gains, top-3 levels and the aux-outcome rollout series. Every resume erased
  their history; this predates v8. Fixed with a regression test. The run was stopped after the
  rollout-650 save and resumed with `--add_rollouts 3350` (total 4000). The diagnostic series for
  episodes 0–64 (rollouts 0–500) are lost. A partial copy for episodes 0–53 survives in
  `_analysis/v8/behaviour_v8.csv`.
- Rollout 650 (76 episodes), honest episodes:
  - **Coverage rising:** maps per bucket [4.1, 6.7, 6.3, 6.7, 9.3, 6.0, 12.1, 18.1], cells 62 → 404.
  - **Story moving:** flags 30/31/39/65/66 now fire honestly (18/15/13/15/3%), with the first honest
    Egg return and "Learned To Catch". The earlier starter-loss worry has cleared: top level 5.4,
    owned 1.0.
  - **Optimisation:** entropy 1.36, still above the 0.6–1.2 band. KL is over target on 61% of
    updates (41% at rollout 300); no hard-KL rollbacks; clip 6.6%; explained variance 0.87.
    Aux balanced accuracy is about 0.97.
  - **Reward mix (last quarter):** coverage 47%, story 34%, battle 12%, catching 5%. The story
    share is first-ever checkpoint payments, which is expected early. No source is dominant.
    `party_depth` is 0 because the party is still one Pokémon.
  - **Behaviour** (episodes 65–75 only):
    - Every wild battle is fled (196 per episode, 0 KOs).
    - Trainer battles: about 1 per episode, 27% won, 73% whiteout or loss.
    - Experience comes only from trainers: 20 per episode; level-ups in 27% of episodes.
    - 0 balls thrown, 0 catches, 0 switches.
    - Pokémon Center heals 1.5 per episode, heal items used 0.45 per episode, trainer battles
      entered at 0.95 HP.
- Guard rails: none is assessable yet, because they are judged over the last 200 episodes.
  Flags 30/31/66 are far below 85%, as expected 16% into a from-scratch run.
- **Watch:** blanket fleeing and no catching. The bench (and so `party_depth`) cannot grow without
  catches, and wild battles are the cheap experience source. If wild KO and catch rates are still
  about 0 by rollout ~1500, consider a v9 change that makes wild fights pay. Candidates:
  first-KO-per-species novelty, or experience-based reward. Both must be farm-safe.

## 2026-12-06 — rollout ~2000 checks (run untouched)

- Sleep gap: the host idled in dark-wake for 1 h 34 m between rollouts 1599 and 1600 (overall).
  The run is now held awake with `caffeinate -i -w <pid>`. Nothing was lost.
- **Decision at the rollout-1500 point: no v9 wild-fight reward.** Wild KOs went 0 → 2.3 per
  episode, experience 28 → 348, catches 0 → 0.12, voluntary switches 0 → 0.5, all without a
  new reward.
- **First honest Falkner win:** episode 249, flag 1213 at step 41,164, 14/14 trainer battles
  won. The lead was level 16 and the party was a single Pokémon. Eight more honest episodes got
  Flash (flag 20, Sprout Tower) with a level-15 lead.
- Three checks:
  1. **`se_move_available_steps` is live.** It was 0 early because the starter is Cyndaquil, with
     only Tackle (Normal) until Ember at level 12. On `in_wild_battle_route_13.state` the block
     reads neutral for Tackle against Normal/Flying, which is correct. In the Sprout Tower
     episodes it is 77–1,883 steps, and it is non-zero in 31 episodes.
  2. **The apparent coverage dip was a bucket-boundary artefact.** With the newer checkpoint the
     last honest bucket is 32.6 maps (median 38), against 25.6 before it, and more episodes end
     past flag 66 (53%).
  3. **Shops:** it walks into Marts all the time: Cherrygrove Mart in 162 of 209 honest episodes,
     Violet Mart in 64. It has never bought anything (`money_spent` = 0). Buying earns nothing:
     the resource potential covers party HP and PP only, so held items are invisible to the
     reward. Added `mart_visits`, `mart_steps` and `mart_menu_steps` to the behaviour tracker
     (they take effect from the next launch) to tell "never opens the clerk's menu" apart from
     "opens it and backs out".
- Goal stop is armed (v7 settings: 8 of the last 10 Falkner battles won with at least 20 in
  total, and at least 5 reaches in the last 100), so the run may end before rollout 4000.

## 2026-12-07 — v8 finished (rollout 4000): evaluation and hand-over

The run completed all 4,000 rollouts (the goal stop never fired: 5 honest Falkner battles, 2 wins
over the whole run).

**Guard rails** (last 200 honest episodes):

| Rail | Result |
|---|---|
| Flags 30 / 31 / 66 ≥ 85% | 100% / 82.5% / 80.5%: a small breach on 31 and 66 |
| Entropy in band ≥ 75% of rollouts; hard-KL rollbacks ≤ 5 | 85%; 2 rollbacks |
| Farm check | Pass: `frontier` is the largest per-episode source (566) |
| Honest cells, peak bucket to last ≤ 15% drop | 819 → 725 (−11.5%), pass |
| `party_depth` small and flat | Small but rising (0 → 1.43 per episode) |

**Plateau.** The archive grew by 5 cells in the final quarter. No honest discovery in the last 234
episodes. The probe ladder's "Entered Violet Gym" fell 70% → 40% between rollouts 2400 and 4000.

**Funnel** (`funnel_report.py`, last 200 honest): flag 66 80%, Flash 14%, battled Falkner 2%, beat
Falkner 1%. 65% of episodes stall after flag 66. The most common final map is Elm's Lab (24:5,
33 of 130), then Route 29 / New Bark: the late policy walks back east instead of north.

**Segment evals** (same states and settings as the v7 baselines):

| Checkpoint | Gym snapshots: battled / beat / Ruins | Pre-battle states: battled / beat | Post-Falkner save (32 × 16,384): egg / maps per ep |
|---|---|---|---|
| v7 final (baseline) | 14% / 3% / 78% | 73% / 33% | — |
| v8 final (rollout 4000) | 0% / 0% / 2% | 0% / 0% | 0% / 17.0 |
| v8 `best_goal` (rollout 2093) | 6% / 3% / 38% | 43% / 27% | 3% / 22.4 |

The final checkpoint regressed. From states just outside Falkner it walks out of the gym, to
Sprout Tower 3F (the flag-20 RC target) and to Elm's Lab. `best_goal` keeps the gym approach. From
the post-Falkner save it reaches the Violet Pokémon Center (where the egg aide waits) in 25 of 32
episodes and gets the Togepi egg once. Neither checkpoint reaches Route 32 south.

**Hand-over:** `post_falkner_v8` warm-starts from `best_goal` weights with the final run's visit
archive (1,332 cells, a superset). Smoke (20 rollouts) confirmed the warm start, curriculum not
carried, 4 probe workers, honest start at Violet Gym (10:7) (6,1), and every new behaviour field
(`map_first_steps`, end state, `last_new_map_step`). Launched 2026-12-07; see
`05-post-falkner-run.md` for how it is judged.

## 2026-12-07 — post_falkner_v8 rollout-400 check: walking backwards; two fixes, restarted

Attempt 1 (kept in `Training Outputs/post_falkner_v8_attempt1/`), 48 honest episodes by rollout 400:

- Honest reward about −476 per episode. **Not a regression:** it is the shaping drain of the two
  potential terms over 49k-step episodes (frontier −570, resource −345), smaller than v8's.
- **Backwards pull.** 75% of honest episodes walk back to New Bark Town (median first entry at
  step 1,652) and Elm's Lab; Elm's Lab is the most common final map. Flag 39 (Route 30 berry)
  fires in 31 of 48 honest episodes and Flash in 13. The post-Falkner save never took the berry,
  so a full-price honest checkpoint sat behind the start. Togepi egg 10%, Union Cave 2%.
- **Stale RC targets.** Flags 65/66 were reverse-curriculum frontier targets with 0% honest. The
  carried v8 archive brought v8's seeded checkpoint and map counts, and frontier selection reads
  those as "seeded play reaches it, honest never does". The start save already has 65/66, so no
  honest episode can ever fire them.

Fixes (general, no per-area tuning):

1. **Behind-start checkpoints.** `checkpoint_story_rank_from` builds an empirical story order from
   a source run's discovery log (first-reach order: 1735 < starters < 30 < 39 < 31 < 65 < 66 <
   20 < 1213). A checkpoint that fires with a rank below the deepest ranked flag set at episode
   start pays nothing and goes to `behind_flag_fire_step_log` (in `episode_behaviour`), not the
   flag log, so competence and RC ignore it. Unranked flags (never reached before, e.g. 45) are
   always forward. It adapts per episode, so seeded starts get their own depth.
   `funnel_report.py` prints the share of episodes with behind-start fires.
2. **Seeded provenance reset.** With `warm_start_curriculum: false`, the warm start also clears
   the archive's seeded checkpoint and map counts (`VisitArchive.reset_seeded_provenance`); cells
   and honest counts stay.

Restarted from scratch (same warm start) on 2026-12-07.

## 2026-12-07 — attempt 2 rollout-400: behind-start rule was inert; fixed, restarted

Attempt 2 (`Training Outputs/post_falkner_v8_attempt2/`, 56 honest episodes):
- The walk back east fell from 75% to 12% of honest episodes (the seeded-count reset and the
  missing berry pull), and Togepi egg rose to 16%.
- But Flash fired in 93% of honest episodes (52/56), at a median step of 2,248, and
  `behind_flag_fire_steps` was empty everywhere: the behind-start rule never applied. The burst
  detector (`_flag_burst_detected`) runs first on each step and seeded the flag baseline without
  computing the start depth, so it stayed `None`. Unit tests called the bonus directly and missed
  it. Fixed with one `_seed_flag_baseline` helper used by both sites, plus a regression test;
  verified in a live env (depth 10 from `post_falkner.state`).
- Sprout Tower 3F became the main final map (32/56). Restarted from scratch so 400 rollouts of
  Flash-paying training do not carry over.

## 2026-12-07 — attempt 3 rollout-400: coverage pays the walk back east; lifelong decay on, resumed

With the behind-start rule working (Flash 31 and berry 18 unpaid fires across 52 honest episodes),
the walk back east returned: New Bark reached in 69% of the last two buckets (median step 1,983),
Togepi egg 4% overall and 0% in the last two buckets.

Why: coverage reward is per-episode (`frontier_lifelong_decay` was off in this lineage since the
2026-07-16 rebuild), so carrying the archive changed nothing about what pays. Honest episodes that
went east earned 428 coverage (856 cells, 34 maps) against 149 (298 cells, 13 maps) for those that
stayed west. The east is the largest known region; attempt 2 only stayed west because Flash was
still paying. The design note in 05 ("coverage reward points at new ground") was wrong.

Change (config only, `post_falkner_v8.json`): `frontier_lifelong_decay: true`, floor 0 (the
inherited default). Each cell pays `1/sqrt(1 + honest visits)`. That is the same no-floor rule
`map_lifelong_decay` already applies to maps, so the July concern (a floor turning re-sweeps into
an annuity) does not arise. With the carried counts, East ground pays about 4.5% (Route 29 median
479 visits, New Bark 538, Cherrygrove 516), Violet 6%, and Union Cave and most of Route 32
(16 cells seen) 100%.

Resumed from the rollout-400 checkpoint (episode 73); the reverse curriculum now targets flag 45
(Togepi egg). The earlier part of the log is `train_part1.log`.

## 2026-12-07 — rollout 800: the egg is a talk; the reverse curriculum had nothing to seed from

Probes at rollout 800:
- Continuation from `post_falkner.state`: 0% on every goal, including the Togepi egg (v8
  `best_goal` before-number: 3%).
- Ladder from `start.state`: gave the egg to Elm 0%, Mr. Pokémon 30% (v8 at rollout 4000: 100%
  and 100%). The pre-Falkner legs are being forgotten. Nothing trains from `start.state` now.

Honest funnel (97 episodes), oldest to newest bucket:
- New Bark reached: 29% → 58% → 92% → 64%.
- Sprout Tower entered: 96% → 75% → 21% → 16%.
- Togepi egg: 8% → 0% → 0% → 0%.

Since the resume, 41 of 45 honest episodes walked east. Lifelong decay did remove the coverage
pull: east episodes earned 15.8 frontier against 9.2 for the rest, and ended far worse overall
(delivered −1,015 against −350). The habit is the warm-started policy's own. Every episode enters
the Violet Pokémon Centre (10:10) at about step 75, then leaves through the Route 31 gate.

Where the egg stalls, checked by hand in the live env (`tools.llm_agent.drive` from
`post_falkner.state`):
- Elm's call rings the moment the player leaves the gym.
- The aide (a scientist at (4,3) in 10:10) does **not** act on entry. The player must stand at
  (4,4), face up, press A and accept (YES is the default). `checkpoint_honest` then pays 60.
- So the gate is a single NPC talk, one tile off the path to the nurse. The policy walks past it.
  Go-Explore seeds inside 10:10 (9 since the resume) walk out within 8–72 steps, mostly 10–31.

The reverse curriculum was inert. The progress bar has shown `rc=45@k1` since the resume, but the
pool for 45 was empty. The env only rings pre-fire states for flags that are already targets.
The two honest egg fires (rollouts 107 and 121) happened before 45 was a target. After that the
honest rate fell to 0, so no ring was ever captured and every "RC" episode fell back to
Go-Explore.

Fix (general, `VecPPOAgent._bootstrap_rc_from_recordings`): when an RC target has an empty pool
and a first-honest recording (`Runs/checkpoints/<flag>/actions.steps`), replay the recording from
the true start once, with the ring on and only that flag targeted, and ingest the ring as an
honest trajectory. Recordings replay exactly, so this rebuilds the states an honest fire would
have left. Checked offline on flag 45: 14 ring states from 57 to 6,649 steps before the fire.
Rank 1 is in Violet City beside the Pokémon Centre door, rank 14 on Route 32. Tests are in
`tests/test_rc_bootstrap_from_recordings.py`.

Resumed from the rollout-850 checkpoint; the log line reads
`bootstrap flag 45 from its first-honest recording: 14 ring states`. The previous segment's log
is `train_part2.log`.

Still open: forgetting from `start.state`. Leave it until the egg leg shows whether RC moves it.

## 2026-12-07 — RC ring rank 1 was 57 steps from the egg; ring base 64 → 8

The bootstrap worked: 9 RC episodes seeded at rank 1 (Violet City beside the Pokémon Centre door).
All 9 failed. Each one walked into the Pokémon Centre and straight out through the Route 31 gate,
so rank 1 was never promoted. With `reverse_curriculum_interval` 64, the log ring's nearest state
is up to 64 steps before the fire. For a goal whose last step is one A press facing one NPC, that
start is a whole walk away.

Change: `reverse_curriculum_interval: 8` in `post_falkner_v8.json`; horizon and log spacing are
unchanged. Rebuilt offline for flag 45, this gives 19 ranks: 9 steps before the fire (in 10:10 at
(3,3), facing the aide), then 17, 25 and so on, out to 5,833. Cost: a save every 8 steps instead
of 64, at about 13 ms per save, which is about 5% of the wall time.

The coarse trajectory was removed from `info.pth` (backup `info.pre_rc8.pth`; `rc_stats` for 45
reset), and the run was resumed. The bootstrap rebuilt 19 ring states. The previous log is
`train_part3.log`.

## 2026-12-07 — the policy all but never presses A at the aide; the bootstrap also builds a SIL demo

With rank 1 at 9 steps, 6 more RC episodes failed. Running the rollout-~1100 policy from that
rank-1 state (10:10 at (3,3), facing the aide) gives `down` 0.992, `a` 0.003. In 8 of 8
samples it walked straight out. The mean entropy (0.94) hides a state where the policy is
deterministic. Seeded starts cannot teach an action that is never sampled.

Change (general): the bootstrap replay also keeps the last `rc_bootstrap_demo_steps` (256)
observations, actions and rewards up to the fire, and adds them as a SIL demo leg for the flag.
It uses the existing demo pool (`sil_demo_fraction` of each SIL batch), and the leg retires
once honest play reaches the flag at `rc_exit_rate`. Demo legs are not checkpointed, so a
resumed run with a filled pool replays once more to rebuild the demo and discards that replay's
ring. `_load_sil_demos` now shares `_add_sil_demo_leg`. File demos keep their start-alignment;
bootstrap legs are end-aligned so the fire is in the last segment.

Resumed: `bootstrap flag 45 ...: 0 ring states, 8 SIL demo segments`. The log before this is
`train_part4.log`. Next check: `a` probability at the rank-1 state, and RC success on 45.

## 2026-12-07 — stopped by hand at about rollout 1,250

About 150 rollouts after the SIL demo was added, the policy at the rank-1 egg state gives `down`
0.999 and `a` about 0.000. RC on 45 stands at 0/9. The demo has not moved the action, and it is
not yet checked whether demo items reach the SIL loss with a positive advantage. The run was
stopped here. Status and next steps are in `06-status-and-next.md`.
