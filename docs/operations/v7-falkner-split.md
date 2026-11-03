# v7 Falkner split: `pre_falkner_v7` + `post_falkner_v7` (2026-11-02)

Operations page for the two-run v7 pair on branch `v7-falkner-split`: what each
run trains, how run 1 stops itself, how run 2 inherits run 1's state, the
commands to launch both, and what to watch in the artefacts while they run.
Design authority is
`Training Outputs/_analysis/v7_falkner_split/plan.md` (decisions D1-D6); this
page restates the operating consequences and cites the code and configs that
implement them. Mechanism internals live in code comments at the point of
implementation.

Sources read for this page: `configs/stages/pre_falkner_v7.json`,
`configs/stages/post_falkner_v7.json`, `emu_files/manifests/post_falkner_rc.json`,
`PoliwhiRL/agents/PPO/goal_stop_monitor.py`,
`PoliwhiRL/agents/PPO/vec_ppo_agent.py`, `PoliwhiRL/agents/PPO/_minibatch.py`,
`PoliwhiRL/environment/visit_archive.py`, `PoliwhiRL/checkpoints.py`,
`Training Outputs/_analysis/v6_verify_20261101/`, and the smoke run directories
named under Related below. The v6 run data, its analysis and the smokes are all
gitignored or ephemeral; everything load-bearing from them is transcribed here.

## Purpose: why the run is split in two

v6 trained for 402 episodes and produced eight Falkner wins — three organic
(episodes 307, 319, 392, at roughly rollouts 2450-3055) and five from seeded
starts. The organic win rate at halt was about 0.75%, and the capability only
appeared in the final ~15% of the run. Three measurements from that run drive
the split:

- **Reaching the gym was never the problem.** Gym-area rungs 65 and 66 fired in
  227 and 216 episodes respectively (163 and 156 of them organic). Yet the
  probe goal "Battled Falkner" (trainer class 1) read 0.0 at rollouts 800, 1600
  and 2400 while "Entered Violet Gym" read 0.9 at 1600. The missing step was
  *starting the in-gym battle*, not walking to it.
- **Winning is easy once the battle starts.** Seeded from pre-battle states, v6
  won 5 of 5. A win rate of 80% or better over *entered* battles is therefore a
  realistic target rather than an optimistic one.
- **Everything after Falkner was never trained at all.** The continuation probe
  read 0.0 on all eleven post-Falkner goals at rollouts 800, 1600 and 2400, and
  the reverse curriculum seeded zero episodes across the whole run
  (`rc_seed_manifests` was empty and no manifest JSONs existed on disk).

One run cannot serve both halves. Left to run to a fixed budget, the pre-Falkner
half saturates: the archive fills with already-solved territory, the frontier
channel pays for re-sweeps, and the honest signal that matters — does the policy
enter and win the gym battle — is drowned in exploration reward from a segment
that stopped being novel. And the post-Falkner half cannot be measured from a
fresh start at all, because reaching it organically is exactly the thing that
takes thousands of rollouts.

So v7 splits the work:

| Run | Config | Trains | Stops when |
|---|---|---|---|
| 1 | `configs/stages/pre_falkner_v7.json` | fresh model, v6 geometry, up to Falkner | the goal-stop monitor latches, or the 4000-rollout cap |
| 2 | `configs/stages/post_falkner_v7.json` | the post-Falkner segment only, from run 1's checkpoint | the 2000-rollout budget (extendable with `--add_rollouts`) |

Run 1 stops *before* saturation, while the win rate is still the interesting
signal. Run 2 inherits the full training state and works only the segment v6
never reached, with reverse-curriculum seeding from a handover state to make the
segment trainable at all, and a continuation probe to measure it.

## Run 1 — `pre_falkner_v7`

Fresh model, v6 geometry (the eleven flat geometry keys are asserted equal
across merged pre / post / v6 by `tests/test_v7_configs.py:178`).
`output_base_dir` is `./Training Outputs/pre_falkner_v7/`; `num_rollouts` is
4000; `goals` is empty; the continuation probe is disabled, because run 2 owns
that measurement. `load_checkpoint` is self-referential — it points at the run's
own `Checkpoints/` directory — which is the v6 auto-resume pattern: a fresh
start finds nothing there and trains from scratch, an interrupted run resumes
where it left off.

### The battle-start story milestone

`story_milestones` carries one entry
(`configs/stages/pre_falkner_v7.json:78-80`):

```json
{"type": "trainer", "trainer_class": 1, "label": "Battled Falkner", "reward": 5}
```

Trainer class 1 prices the trainer-milestone rung
`trainer_rung_id(1)` = `(1 << 19) + 1` = **524289**
(`PoliwhiRL/environment/visit_archive.py:89`). That rung is what the goal-stop
monitor reads as ENTERED, so the milestone is not only an incentive — it is what
makes battle starts *persist* as episode data at all. Without a priced
`story_milestones` entry the rung never fires and the monitor has nothing to
count.

It is one-shot per fresh episode and cannot be farmed: gym leaders do not
re-battle, so rung 524289 can only fire once per episode, and the reward is
paid on the first fire. The win itself is paid separately by the checkpoint
source on flag 1213, so +5 on a one-shot event is a deliberate tilt toward
*entering* rather than a second payment for winning (plan risk R2).

### The goal-stop monitor

Criterion D1, verbatim. Per **honest** episode (seeded episodes are excluded
from every counter), two booleans are recorded:

- **ENTERED** — trainer-milestone rung 524289 fired in that episode.
- **WON** — event flag 1213 (`beat_falkner`) fired in that episode.

The run stops at the first rollout where **all three** legs hold:

| Leg | Condition | Config key | Value |
|---|---|---|---|
| (a) | total honest entered >= `goal_stop_min_total` | `goal_stop_min_total` | 20 |
| (b) | of the last `goal_stop_window` honest ENTERED episodes, wins >= `goal_stop_min_wins` | `goal_stop_window` / `goal_stop_min_wins` | 10 / 8 |
| (c) | reach floor: entered >= `goal_stop_reach_min` in the last `goal_stop_reach_window` honest episodes, and that window must be **full** | `goal_stop_reach_window` / `goal_stop_reach_min` | 100 / 5 |

Keys live at `configs/stages/pre_falkner_v7.json:52-59`, together with
`goal_stop_enabled: true`, `goal_stop_flags: [1213]` and
`goal_stop_enter_milestones: [524289]`.

Each leg covers a distinct failure mode: (a) stops a lucky early streak from
ending the run; (b) is the requested "high percentage of entered battles won";
(c) stops the run from qualifying by simply ceasing to enter the gym — a policy
that never enters has no recent losses, so (b) alone would be vacuously
satisfiable.

Leg (c) also requires the reach window to be full, so the monitor cannot latch
before 100 honest episodes have been recorded
(`PoliwhiRL/agents/PPO/goal_stop_monitor.py:91`).

The latch is idempotent: once set it stays set, and it freezes the deciding
counts, so later losing episodes cannot un-stop the run. The break happens at the
loop tail beside the existing early-stopping check — `_check_early_stopping`
(`PoliwhiRL/agents/PPO/vec_ppo_agent.py:764`) is called at `:1040` and
`_check_goal_stopping` (`:801`) at `:1043` — so the post-loop final save runs and
the run's last checkpoint is a complete one. The announcing print is one line of
the form

```
[goal-stop] stopping at rollout <N>: {'total_entered': ..., 'total_won': ..., 'recent_wins': ..., 'min_wins': ..., 'entered_window': ..., 'min_total': ..., 'reach_entries': ..., 'reach_window': ..., 'reach_min': ...}
```

where the dict is `GoalStopMonitor.reason_counts()`, snapshotted at latch time.
The reason is persisted in `info.pth` as `stop_reason` (`:3373`): `"goal_stop"`
when the monitor latched, `"completed"` when the rollout budget ran out.
`stop_reason` is a new key with no prior meaning anywhere in the tree.

The fail-safe is the 4000-rollout cap: if the organic entered-battle rate never
clears the 5% reach floor, the run ends on budget rather than on competence
(plan risk R4), and `stop_reason` says which happened.

### The three `goal_stop_*` episode-data series

Appended once per episode alongside the other per-episode series, and threaded
through to `Results/metrics/training_metrics.json`. All three carry **NaN when
the monitor is disabled** — the project convention that NaN means "unmeasured",
not "zero".

In the metrics JSON the three series carry `null` for unmeasured
(disabled-monitor) rollouts — non-finite values are converted on the way into
the payload, keeping the JSON standard-parseable; `info.pth` keeps NaN per the
project convention, and the plot path keeps NaN as a rendered gap.

| Series | Holds | Feeds |
|---|---|---|
| `goal_stop_total_entries` | cumulative honest episodes that ENTERED (rung 524289) | leg (a) against `goal_stop_min_total` 20 |
| `goal_stop_total_wins` | cumulative honest episodes that WON (flag 1213) | context for leg (a); the headline win count |
| `goal_stop_recent_wins` | wins among the last `goal_stop_window` (10) honest ENTERED episodes | leg (b) against `goal_stop_min_wins` 8 |

Note the asymmetry: `goal_stop_total_wins` counts honest wins over *all* honest
episodes, while `goal_stop_recent_wins` counts only over the sliding window of
honest episodes that *entered*. A run can therefore show a healthy total win
count and still fail leg (b), if those wins are spread thin across a much larger
number of entries. `goal_stop_recent_wins` is the sum of the entered-only window
deque, so until ten honest entered episodes have accumulated it reads over a
shorter window than its name implies.

Plumbing, for anyone chasing a missing series: all three are appended once per
episode at the record site in `_collect_rollout`
(`PoliwhiRL/agents/PPO/vec_ppo_agent.py:1303-1323`), declared in **both**
`episode_data` init dicts (`:672-674` and `:3792-3794`) so the resume allowlist
keeps them, passed to the plotter as `_plot_metrics` keyword arguments
(`:3151-3153`), and written into the metrics JSON by
`PoliwhiRL/utils/visuals.py::_render_metrics` (`:1047-1049` for the plot,
`:1307-1316` for the JSON keys).

### Threshold rationale from the v6 statistics

- **`goal_stop_min_total` = 20 entries.** v6's entire yield was 8 wins across
  402 episodes, only 3 of them organic. A ten-episode window drawn from that
  base rate would be noise; twenty cumulative entries is more than double
  anything v6 achieved and makes the window in leg (b) mean something.
- **8 wins in the last 10 entries.** Not arbitrary optimism: seeded from
  pre-battle states v6 won 5 of 5, so once the approach is learned a >= 80%
  win rate over entered battles is the measured behaviour, not a hoped-for one.
  Eight of ten is that rate expressed as a window small enough to react and
  large enough not to fire on a streak.
- **5 entries in the last 100 honest episodes (5% reach floor).** v6's organic
  win rate at halt was ~0.75%, and its organic *entry* rate was lower still
  (probe goal "Battled Falkner" 0.0 at every probe). Five percent is roughly an
  order of magnitude above v6's organic performance — high enough that clearing
  it means the milestone changed the policy, low enough that it is reachable
  inside 4000 rollouts.
- **4000-rollout cap.** v6 found organic Falkner wins at rollouts ~2450-3055,
  i.e. in its final ~15% of a ~3000+ rollout run, *without* a priced
  battle-start milestone. 4000 leaves headroom over the point where the
  capability emerged, plus the incentive v6 lacked, without funding a second
  full saturation cycle.

### Smoke evidence

A 20-rollout scratch run: probe cadence lowered to every 10 rollouts, 2 probe
episodes of 512 steps, long and continuation probes off, output to a scratch
directory. All 20 rollouts ran fresh — the log carries
`No checkpoint found ... starting from scratch` — and the process exited 0 in
about 2.6 minutes of wall time with no traceback.

The three `goal_stop_*` keys are present in **both**
`Results/metrics/training_metrics.json` and `info.pth`'s `episode_data`. Their
values are `[]`: no episode completed inside the 5120 env steps the smoke
allowed, and key presence was the acceptance (plan slice S4). `info.pth` carries
`stop_reason: "completed"`, `early_stopped: False` and `total_rollouts: 20`.

Story milestones priced without error — the ladder logs `Battled Falkner=0%` at
rollouts 10 and 20, which is the trainer-class-1 rung being read and reported,
not a parse failure.

## Run 2 — `post_falkner_v7`

`output_base_dir` is `./Training Outputs/post_falkner_v7/`; `num_rollouts` is
2000. The stage-level key set matches run 1 verbatim, which is a
strict-load requirement: a checkpoint written under one geometry will not load
into another. The goal-stop keys are absent, so the monitor is disabled in this
run and its three series carry NaN.

### The handover

`load_checkpoint` is `./Training Outputs/pre_falkner_v7/Checkpoints`
(`configs/stages/post_falkner_v7.json:5`), a literal that survives config merge
unchanged. Loading is strict and carries the whole training state, not just the
network: weights, optimizer, `episode_data`, the visit archive, and the
Go-Explore / reverse-curriculum pools. `total_rollouts` and `start_episode`
continue from run 1 rather than restarting at zero, so the rollout axis in the
metrics is cumulative across the pair and the probe ladder's rollout-800 marks
are comparable between runs.

The handover path is the one already proven by the v6 A/B arms: load a
checkpoint, point `output_base_dir` somewhere new, and the run continues from
that state in the new directory without touching the source run's artefacts.

### The RC seed manifest mechanism

Run 2 seeds post-Falkner episodes through the existing reverse curriculum, from
one handover manifest:

```json
{"captures": [{"flag": 45, "rc_rank": 1, "path": "emu_files/states/post_falkner.state"}]}
```

at `emu_files/manifests/post_falkner_rc.json`, named by
`rc_seed_manifests` (`configs/stages/post_falkner_v7.json:109`).

**Why flag 45.** `got_togepi_egg`
(`PoliwhiRL/checkpoints.py:19`) is the earliest post-Falkner *recordable durable*
flag, which is a hard constraint on the choice: map rungs are excluded from RC
targets and their captures are dropped at ingestion, so the manifest flag must
be a recordable durable flag in `DERIVED_FLAG_TABLE`. In
`emu_files/states/post_falkner.state`, verified read-only in PyBoy, flag 1213
reads 1 (Falkner is beaten) while flag 45 reads 0 — the state sits exactly on
the boundary the run is meant to cross. Live replays from this state showed the
v6 policy reaching flag 45 in 37-82 steps on 2 of 4 seeds.

Three changes were needed for a manifest to work on a *resumed* run, which is
what run 2 is. Mechanism detail is in the code comments at each site; the
summary of each is one paragraph.

**Guard drop.** `_seed_rc_pool` used to be called only when
`not self._loaded_checkpoint`, so manifests were ignored entirely on any resumed
run — and run 2 is by construction a resumed run. The guard is gone and the call
now runs on both paths, reusing the `snap_dir` local
(`PoliwhiRL/agents/PPO/vec_ppo_agent.py:837`). The snapshot directory is a
`train_agent` local that does not exist yet when `_restore_curriculum_state`
runs, which is why the fix is to drop the guard rather than to seed from the
restore path. Fresh-run behaviour is byte-identical: same line, guard removed.

**SKIP dedup on (flag, rc_rank).** With the guard dropped, every
`--add_rollouts` continuation re-runs ingestion, `_ingest_rc_captures` appends
unconditionally, and its eviction path *deletes files*. Seeding the same capture
twice would therefore duplicate a trajectory and could delete the pool's own
snapshot. `_seed_rc_pool` now skips any manifest entry whose (flag, rc_rank)
the restored pool already holds, printing
`manifest capture flag=45 rank=1 already in pool; SKIPPED (existing entry kept)`
(`PoliwhiRL/agents/PPO/vec_ppo_agent.py:1878`). The existing entry is kept
as-is: no copy, no ingest, no deletion. This is what makes re-ingestion
idempotent and continuations safe (plan risk R7).

**Force-registration into `rc_targets` at level 1.** RC targets are normally
selected from honest fire rates with `0.0 < rate < target_rate`, so a flag that
has *never* honestly fired — which is exactly the case for flag 45 at rollout 0
of run 2 — can never be selected. Manifest flags are recorded in
`self._rc_manifest_flags` on both paths and merged into `rc_targets` after the
honest-rate selection and outside its guard
(`PoliwhiRL/agents/PPO/vec_ppo_agent.py:1640-1644`), at level 1 and allowed to
exceed `reverse_curriculum_max_targets`. The merged list is what gets pushed to
the visit archive (`:1659`), so the env-side capture gate includes the flag.
`setdefault` on the level keeps a promotion earned later by seeded success from
being clobbered. Because `_update_competence` runs once before the loop and then
every rollout, flag 45 is targetable from rollout 0.

`curriculum_state.rc_targets` and `curriculum_state.rc_stats` are persisted in
`info.pth`; `rc_stats[45]` gains an entry only when a 45-seeded episode actually
ends, which is why plan slice S5 treated it as a best-effort rather than a
deterministic check — and why all three smokes missed it. That miss is traced
under [the startup transient](#the-startup-transient) below, not left open.

### The probe ladder

Three probe tiers, all persisted as `episode_data` lists in `info.pth`:

| Tier | Frequency | Episodes | State | Goals |
|---|---|---|---|---|
| regular (`probe_*`) | 800 | 10 | fresh start | the 28-goal v6 ladder, unchanged |
| long (`long_probe_*`) | 2000 | 5 | fresh start | as v6 |
| continuation (`continuation_probe_*`) | 800 | 4 | `./emu_files/states/post_falkner.state` | the 11 post-Falkner goals |

The continuation probe is the measurement this run exists to produce: the same
eleven goals that read 0.0 at every probe in v6, now run from the state run 1
handed over, at `continuation_probe_episode_length` 16384. Its goal list runs
from flag 45 through Route 32, Union Cave, Route 33, Azalea Town, Slowpoke Well,
Bugsy, the Farfetch'd herd, HM01 Cut and Goldenrod City
(`configs/stages/post_falkner_v7.json:208-220`). Run 1 carries the identical
block with `continuation_probe_enabled: false`.

### Smoke evidence

200 rollouts against the v6 checkpoint
(`./Training Outputs/open_world_v6/Checkpoints`) as a stand-in for run 1's
not-yet-produced checkpoint, into a scratch output directory, with the
continuation-probe frequency lowered to 50. The original v6 run directory was
sha256-snapshotted before and after, because RC pool pruning deletes referenced
files in place. The smoke was run twice (post, post2), and a third 100-rollout
knob-verification run (post3) followed — these are the "three smokes" referred
to below; every deterministic acceptance passed on both 200-rollout runs.

- **Strict load.** `param_count 835431`, continuing from episode 402 — the whole
  training state carried over rather than restarting.
- **Manifest ingested into the restored pool.** `rc_pool[45]` holds flag 45 at
  rank 1, and the copy in the scratch snapshot directory is byte-identical to
  `emu_files/states/post_falkner.state` at 200554 bytes.
- **Flag 45 persisted as an RC target.** `rc_targets` in the smoke's own
  `info.pth` ended at `[39, 66, 20, 1213, 45]` on the first run and
  `[39, 20, 1213, 45]` on the second. Flag 66 left the set naturally once its
  honest rate reached the 0.8 exit rate; flag 45 stayed, held there by
  force-registration exactly as designed.
- **Continuation probe fired** at rollouts 3050, 3100, 3150 and 3200, all eleven
  goal series persisted, and 0 of 4 probes succeeded on any goal — the expected
  result, since the restored v6 policy was never trained past Falkner.
- **The source run was left untouched.** 2621 of 2621 files sha256-verified after
  restore, both times, including the 135 `rc_*.state` files each run evicted.
- **Bonus, and live proof of the committed milestone chain.** The first run logged
  `[Checkpoint] first honest 'Battled Falkner' at step 12538 (episode 417)`: the
  resumed v6 policy walked into the Falkner battle organically and the
  trainer-rung checkpoint recording captured it, state file plus a 12537-frame
  mp4.

The best-effort half of that acceptance — `rc_stats[45]` present, at least three
rc-seeded episodes — missed in all three smokes. The trace is in
[Seeding in run 2](#seeding-in-run-2-what-the-smokes-measured) below; it is a
property of short runs, not a fault in the mechanism.

A 400-rollout confirmation smoke (post4) verifying the seeded regime past the
startup transient (acceptance: >= 8 rc-seeded episodes, >= 2 flag-45 jobs,
`rc_stats[45]` present): **PASSED** all three, on the v6-checkpoint stand-in
with the knob-updated config. The run covered rollouts 3000->3400, exit 0,
2.67 h wall, no `seed failed` lines, no tracebacks.

The 48-episode window recorded 12 rc-seeded episodes — honest 36 / rc 12 /
goexplore 0, still partly transient, but the final six recorded episodes were
ALL rc-seeded — plus 2 flag-45 rc jobs and
`rc_stats[45] = {episodes: 2, successes: 0}`; jobs per flag were
{20: 5, 39: 2, 45: 2, 1213: 3}. The first seeded episode completed at about
rollout 3210 of 3400 (~210 into the window) and the first flag-45 seed at
about rollout 3280, matching the wave model's prediction.

The best-effort target missed: both flag-45 seeds stagnated (19,585 and 6,503
steps, `success=False`, truncation 'stagnation'), consistent with the 0/24
continuation-probe record across all four smokes. The seeding mechanism is
proven end to end; post-Falkner competence is precisely what run 2 exists to
build, and `rc_stats[45]` successes are its primary progress signal. Because
early seeds stagnate rather than complete in tens of steps, run 2's seeded
episodes should be expected to be LONG at first (post4 medians: seeded ~17.7k
steps vs honest ~27.4k, all stagnation-truncated); the fast cycle only
materialises as the success rate climbs.

The merge-timing diagnostic is resolved: flag 45 was in `rc_targets` from the
FIRST post-resume `curriculum_log` boundary (3050) in all four runs, and the
code ordering confirms that the force-registration merge (`_update_competence`,
`PoliwhiRL/agents/PPO/vec_ppo_agent.py:1640-1644`) runs before the first env
reset. An earlier smoke report of "45 only from 3100" was a misread,
conflating restored v6-era log entries with flag 66's natural exit at honest
rate 0.8 (= the exit rate).

One further stand-in-checkpoint observation: an honest episode (ep406) fired
'Battled Falkner' and earned a first-honest checkpoint recording while the
probe ladder showed 0% for the same rung — the stochastic training policy
still reaches content the probes do not.

## Seeding in run 2: what the smokes measured

An earlier draft of this page priced run 2's seed share from the config's
decision chain. The smokes falsified that arithmetic as a description of the
first few hundred rollouts, and the seeding knobs were retuned in response. What
follows is the measured account.

### The knobs as shipped

| Key | Value | Why |
|---|---|---|
| `reverse_curriculum_seed_fraction` | **1.0** (`configs/stages/post_falkner_v7.json:123`) | RC takes 100% of the seeded picks. Frontier seeding into the saturated pre-Falkner archive is worthless for this run, and 1.0 makes seeding independent of frontier-pool health — the restored pool reported live counts of `[0x10, 3, 5]`, which is thin |
| `goexplore_seed_fraction` | **0.85** (`:145`) | raises the seeded share of the episodes left after the probe pick |
| `goexplore_probe_fraction` | **0.125** (`:144`) | never-seeded probe workers drop from 4 of 16 to 2 of 16 |
| `reverse_curriculum_max_targets` | 4, unchanged (`:126`) | with restored honest rates the weak auto-targets 20 and 1213 have empty pools, so the RC draw concentrates on 39 / 66 / 45 by pool availability whatever the cap allows |

Modelled steady state: about 0.875 of episodes are still eligible after the probe
pick, times 0.85, so roughly **74% of run 2's episodes are RC-seeded**. The
honest series survives — about 26% of episodes, plus the two dedicated honest
workers.

### The startup transient

Plan slice S5's best-effort acceptance — `rc_stats[45]` present, at least three
rc-seeded episodes — MISSED in all three smokes: `rc_stats[45]` was absent and
flag-45 seeded episodes numbered zero. That miss was plan risk R6, and it is now
closed rather than open. The cause is traced structurally, and the code and all
three runs agree on it: a **startup wave transient**, in three parts.

1. **At load all 16 envs reset honest.** Seeding decisions are taken only at
   episode dones, inside `_cycle_env_state`. The wave-1 episodes then run
   11.6k-23.2k steps each — roughly 45 to 100 rollouts apiece — before any of
   them can be replaced by a seeded start.
2. **The decision lags by one.** Workers auto-reset before the agent processes
   the done, and `set_state_path` takes effect at the *next* reset. An env needs
   about two completions before a seeded episode can start, and about three
   before one can be recorded.
3. **So a 100-200-rollout smoke window cannot record seeds.** The expected count
   of recorded rc-seeded episodes is 0-1 even with perfect knobs. Observed: 1 of
   31, 0 of 22, 0 of 12.

There is no untraced suppressor. The earlier suspicion of a tenfold gap between
the predicted and the observed seed count is fully explained by (1) and (2).

Corroboration that the whole chain does work, end to end: the first smoke's
episode 428 carries `seeded=True` with `rc_job=[39, 2, True]` — an RC-seeded
episode that completed and succeeded through the slice-S2 code path.

### Production implication

In `post_falkner_v7` the first ~100-200 rollouts are a startup transient of
honest wave-1 and wave-2 episodes out of New Bark. They re-walk mastered
pre-Falkner territory, so they are not wasted — they feed the honest series and
revalidate the handed-over policy — but they cost roughly 5-10% of the
2000-rollout budget. From about rollout 150-250 the run enters the fast seeded
regime, where a successful flag-45 seed terminates in tens of steps rather than
thousands.

A code change that seeds wave 1 at load would remove the transient. It was judged
out of scope for v7 — no RC redesign beyond what the handover needs — and is
recorded here as a follow-up candidate.

One property of the handover to keep in mind when reading `rc_stats[45]`: flag
45's RC pool holds exactly ONE trajectory, the manifest state at rank 1. Captures
for 45 cannot grow organically, because honest episodes start in New Bark and
`_filter_rc_captures` drops a seeded job's own flag. Every 45-seed therefore
replays the same handover position, and rank promotion for flag 45 is inert by
design.

**Known observability gap.** Frontier-seeded and rc-seeded episodes are
distinguishable in `info.pth` only by whether `episode_rc_job` is null; there is
no `episode_seed_key` series. Follow-up candidate.

**Judge the honest bucket.** Project convention, and the rule that caught the
2026-07-20 regression: seeded episodes start deep in already-solved territory, so
their reward and coverage are inflated. With roughly 74% of run 2's episodes
RC-seeded by design at steady state, the honest/seeded split matters more here
than anywhere else in the project. Read `summary.honest_*` and bucket the honest
indices over episode order; the aggregate `mean_reward` can climb while the
honest policy collapses.

## Commands

Run 1, then run 2. Order matters: run 2 strict-loads run 1's final checkpoint
from `./Training Outputs/pre_falkner_v7/Checkpoints/`, so it cannot start until
run 1 has written one.

```
uv run python main.py --use_config configs/stages/pre_falkner_v7.json
```

```
uv run python main.py --use_config configs/stages/post_falkner_v7.json
```

Either run can be extended in place with `--add_rollouts N`, which is additive
to the config's `num_rollouts` and resumes from the run's own checkpoint
directory. For run 2 this re-runs manifest ingestion once, and the SKIP dedup is
what makes that idempotent — expect the
`already in pool; SKIPPED (existing entry kept)` line on every continuation and
treat it as the normal case, not an error.

### Expected wall times

At the rate measured on this machine by the post4 smoke — 400 rollouts in
2.67 h, ~0.67 h per 100 rollouts at 16 envs — plus probe and checkpoint
overhead:

| Run | Rollouts | Expected wall time |
|---|---|---|
| `pre_falkner_v7` | up to 4000 | ~27 h |
| `post_falkner_v7` | 2000 | ~13-14 h |

Run 1 ends early if the monitor latches, so ~27 h is the cap, not the
expectation. Rollout wall time is step-budget-bound, so episode structure
barely affects it — the end of the startup transient will not reshape the
rate. This supersedes the earlier estimate built from the v6 A/B arms (~1.5-2
h per 200 rollouts, giving ~30-40 h and ~15-20 h), which had assumed run 2's
cost per rollout would change shape once successful seeded episodes, orders of
magnitude shorter than honest ones, took over.

## What to watch

### Run 1

The goal-stop monitor's counters, both windows and the latch persist in
`curriculum_state` (`info.pth`) and are restored on resume or `--add_rollouts`
continuation: an interrupted run continues accumulating and the three
`goal_stop_*` series carry on without a discontinuity. A run that already
goal-stopped will re-stop immediately under `--add_rollouts` (the criterion
state is restored); to train past a goal-stop, override `goal_stop_enabled` to
false.

- **The `[goal-stop]` print and `stop_reason` in `info.pth`.** The print fires
  when the monitor latches; `stop_reason` distinguishes `"goal_stop"` (stopped
  on competence) from `"completed"` (ran out the 4000-rollout budget). Check
  `stop_reason` first, before any coverage number — it says whether the run
  answered its question.
- **`goal_stop_total_entries` accumulating.** A rising series means the policy
  is finding the battle at all, which is the behaviour the +5 milestone was
  added to create. Flat at zero means it is not, and nothing else in the run
  matters much.
- **`goal_stop_recent_wins` against the 8 threshold.** This is leg (b) live.
  Sustained values at or above 8 with `goal_stop_total_entries` past 20 mean a
  stop is close.
- **If the 4000 cap hits without stopping**, read the three series to see which
  leg failed (plan risk R4):
  - `goal_stop_total_entries` below 20 and `goal_stop_recent_wins` high → the
    reach floor is the binding constraint; the policy wins what it enters but
    enters too rarely.
  - entries plentiful and `goal_stop_recent_wins` below 8 → the win rate is the
    binding constraint; the policy enters and loses.
  - entries below 5 in the last 100 honest episodes → leg (c) is blocking, and
    the run is not entering the gym at all in its recent history.
  The follow-ups — raising the battle-start reward above 5, or targeted seeding
  of pre-battle states into run 1 — are out of scope for v7 as shipped. Record
  which leg failed and decide before changing either knob.

### Run 2

- **`curriculum_state.rc_stats[45]`** in `info.pth` — `{"episodes", "successes"}`
  for flag-45 seeds. Absent means no 45-seeded episode had ended by that
  checkpoint, which is *expected* for any checkpoint inside the first ~100-200
  rollouts (the startup transient); present with a rising `successes` fraction
  means the handover state is being converted.
- **The continuation-probe goal rates over rollout order.** Eleven goals that
  were 0.0 at every probe in v6. Any goal leaving zero is progress; the ordered
  list also shows *where* the segment stalls, which is the input to designing
  the next one.
- **The startup transient, and when it ends.** Expect the first ~100-200
  rollouts to be honest wave-1 and wave-2 episodes out of New Bark, re-walking
  mastered pre-Falkner territory, with no recorded rc-seeded episodes at all.
  That is the expected early-run pattern, not a defect: seeding decisions happen
  only at episode dones and take effect one reset later. From about rollout
  150-250 the seeded regime should take over and episode length should collapse.
  Honest wave-1 episodes still being the only ones recorded past rollout 300
  *would* be a defect.
- **`rc_targets` holding 45.** The smoke showed the honest-rate targets coming
  and going as their rates crossed the exit rate (66 left, 45 stayed). A run
  whose `rc_targets` loses 45 has lost the handover, since nothing else can
  re-register a flag that never honestly fired.
- **Honest vs seeded buckets**, per the project convention: judge honest only.
  With roughly 74% of episodes RC-seeded by design at steady state, the aggregate
  reward here is close to meaningless. Frontier-seeded and rc-seeded episodes are
  separable only by whether `episode_rc_job` is null.
- **Entropy trend.** v6 ended at 0.8393. A gentle easing downward is sharpening;
  a fast fall toward ~0.6 warrants attention. Read it beside
  `rollout_accepted_epochs`: under the exact-KL mechanism at `ppo_target_kl`
  0.02, roughly half of all rollouts cut at epoch 2 or 3 (see the open-knob
  section below), so the policy moves in smaller accepted steps than any
  full-epoch-completion figure inherited from v6 would suggest.

## Open knob: `ppo_target_kl`

Both v7 configs ship `ppo_target_kl: 0.02`
(`configs/stages/pre_falkner_v7.json:39`,
`configs/stages/post_falkner_v7.json:39`), mirroring v6 verbatim so that the
pair differs from v6 only in the ways this page describes.

That is a deliberate hold, not an endorsement — but read the v6 A/B evidence with
one correction first. Commit `7ddea03` replaced the per-epoch approx-KL-mean break
with an exact categorical KL measured on a fixed 64-segment subsample
(`ppo_kl_segments`, `PoliwhiRL/agents/PPO/_minibatch.py:91`) plus a hard-KL
rollback of the offending epoch. "Full-epoch completion" under the old mechanism
and under the new one are not the same quantity, so the v6 Option-B arm's
55.4% to 85.4% result — and its 0.95 to 0.63 entropy move — do not transfer to
this pair. (That arm's own numbers are still on disk at
`Training Outputs/_analysis/v6_verify_20261101/arms/ws3_arm_results.json`,
condensed at [`v6-verification-2026-1101.md`](v6-verification-2026-1101.md); they
answer a question about a mechanism this branch no longer runs.)

What the new mechanism measures at `ppo_target_kl` 0.02 on the restored v6
checkpoint, excluding the first one or two restore-boundary rollouts (they carry
NaN `accepted_epochs`, no update applied):

| Window | `accepted_epochs` mean | share at the full 4 | distribution | `approx_kl` (max accepted exact KL) mean / p90 / max |
|---|---|---|---|---|
| post4, rollouts [3000:3400] | 3.241 | 143/398 (35.9%) | {1: 4, 2: 39, 3: 212, 4: 143} | 0.02371 / 0.02833 / 0.05434 |
| post3, rollouts [3000:3100] | 3.367 | 46/98 (46.9%) | {2: 10, 3: 42, 4: 46} | 0.02315 / 0.02854 / 0.04150 |
| post2, rollouts [3000:3200] | 3.278 | 72/198 (36.4%) | {2: 17, 3: 109, 4: 72} | 0.02343 / 0.02802 / 0.04559 |

`kl_rejected` and `replay_rejected` were 0 in all three windows (post4: 0/398
each, its two leading restore-boundary NaN rollouts excluded) — no update was
thrown away outright, only cut short.

The KL distribution hugs the 0.02 target (p90 around 0.028), so roughly 53-64% of
rollouts cut at epoch 2 or 3 under the new mechanism. Raising `ppo_target_kl` to
0.03 would admit the p90 band and is defensible on these numbers; the configs
ship 0.02 to mirror v6. This is an owner decision before launch, and it is a
one-line edit in each of the two files. The goal-stop thresholds above were
derived from v6 statistics gathered at 0.02.

## Related

- [`run-triage.md`](run-triage.md) — the evidence order for judging either run
  from its artefacts, and the honest-vs-seeded rule in full.
- [`v6-verification-2026-1101.md`](v6-verification-2026-1101.md) — the v6
  measurements this page's rationale rests on.
- [`../reference/ram-mapping.md`](../reference/ram-mapping.md) — flags 45 and
  1213 in the canonical RAM reference.
- [`../roadmap.md`](../roadmap.md) — where the v7 pair sits in the forward plan.
- `Training Outputs/_analysis/v6_verify_20261101/` — the v6 audit itself:
  `ws1_results.json`, `ws2_results.json`, `VERIFICATION_FINAL.md` and the A/B
  `arms/` directory, including `arms/snapshot_verify.py`, which is what protected
  the original v6 run directory during the post smokes. Gitignored, but present
  in this working tree.
- The v7 smokes — `pre`, `post`, `post2`, `post3`, `post4` — ran into scratch
  output directories under the session temp dir (`$TMPDIR/opencode/v7_smoke/`).
  They are **ephemeral**: not committed, not part of the run-artefact tree, and
  they will not outlive the session. Everything load-bearing from them is
  transcribed into this page.
