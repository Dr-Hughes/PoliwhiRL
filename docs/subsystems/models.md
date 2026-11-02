# Subsystem: models

What this page is for: the shape of the policy/value network, its two
memories, the auxiliary outcome head, and why each piece is the way it is.
Exact numbers (parameter counts, widths) are deliberately left to the code and
to `tools/training_health_report.py`'s Capacity section, which reads them off a
run's own `actor_critic.pth` and `run_config`.

**Sources**: `PoliwhiRL/models/PPO/PPOTransformer.py`,
`PoliwhiRL/models/PPO/ppo_model_implementation.py`,
`PoliwhiRL/models/CNN/GameBoy.py`, `PoliwhiRL/environment/obs_layout.py`,
`PoliwhiRL/environment/event_memory.py`, `PoliwhiRL/replay/vec_ppo_storage.py`,
`PoliwhiRL/agents/PPO/_minibatch.py`, `tests/test_vec_ppo_correctness.py`,
`tests/test_tile_cnn.py`, `tests/test_event_memory.py`.

---

## The network

```
screen ─ TileGridCNN (+ terrain grid, visited grid) ─┐
                                                     ├─ fuse ─ MemoryBlock × num_layers ─ event-memory read ─ LayerNorm ─┬─ actor
obs vector ─ RAMEncoder (scalars, flags, map/music ids) ┘          (last mem_len steps)      (episode event log)          ├─ critic
                                                                                                                          └─ outcome head (aux)
```

The observation vector is split by the sections defined in
[`obs_layout.py`](../../PoliwhiRL/environment/obs_layout.py) — scalars,
categorical ids, story flags, event memory, screen grid — not by position
arithmetic. See [environment.md](environment.md#observation-vector) for what
each section holds.

| Module | Role |
|---|---|
| `cnn` (`TileGridCNN`) | screen + the terrain-class grid and visited grid, embedded onto the tile grid |
| `ram_encoder` (`RAMEncoder`) | one hidden layer over the scalars, the story flags, and embeddings of the current map id and music track |
| `fuse` | `Linear(d_model + d_ram, d_model)` |
| `blocks` (`MemoryBlock` × `num_layers`) | short-term memory over the last `mem_len` steps |
| `events` (`EventMemoryReader`) | cross-attention to the episode's event log |
| `final_norm`, `fc_actor`, `fc_critic` | heads |
| `outcome_head` | auxiliary: predicts the next action's outcome from (state, action) |

Geometry comes from config (`d_model`, `d_ram`, `n_heads`, `num_layers`,
`mem_len`, `ram_hidden_dim`), with defaults in
`configs/default_configs/core_settings.json`; `run_config` in `info.pth`
records what a run actually used.

### Dropout must stay at zero

The rollout forward (which stores `old_log_probs`) and the update forward
(which recomputes them) would sample different dropout masks, corrupting PPO's
ratio before any policy change; the trainer never switches to `eval()` during
rollout. `ppo_dropout` defaults to 0.0 for that reason.

---

## Two memories, two time scales

The goal is a policy that can link events hundreds or thousands of steps
apart. One mechanism cannot do that cheaply, so there are two.

**Short-term: `MemoryBlock`.** A pre-LayerNorm Transformer-XL block that
attends over the last `mem_len` steps. The memory carried between calls is
the block's input stream, detached at segment boundaries (standard
Transformer-XL), so gradient flows only within a training segment of
`sequence_length` steps.

- Recency is a learned per-head bias on the attention scores, indexed by how
  many steps back a key is (`rel_bias`, zero-initialised). Because the bias
  depends only on the query–key distance, a whole segment is one causal
  attention call and computes exactly what single-step rollout computed for
  each frame. `tests/test_vec_ppo_correctness.py` pins that equality,
  including resets inside a segment, and the update's replay check
  (`ppo_replay_tolerance`) enforces it on every live rollout.
- Memory slots that are all zeros (a fresh episode, or history cleared at an
  episode end) are masked out rather than attended as zero vectors; the
  caller zeroes a row's memory when its episode ends.
- Because the attention is one call rather than a Python loop over the
  segment, a longer window is close to free: on MPS a 512-step training
  minibatch costs the same at `mem_len` 64 and 256.

**Long-term: the event log.** `gym_env`'s `EventLog`
(`event_memory.py`) records the last `EVENT_SLOTS` things that happened this
episode — a map entered, a story flag set, a battle won or ended, a Pokémon or
key item gained, a whiteout, a heal — each as raw numbers (type, map id,
position, age, detail). The log rides in every observation, so at update time
`EventMemoryReader` re-encodes it with the current weights: the gradient
reaches a memory of any age, which the detached Transformer-XL cache cannot
offer. Events are coarse on purpose; a map visit lasts tens to hundreds of
steps, so the log reaches back thousands. The map-id embedding is shared with
the RAM branch's current-map input, so a map means the same thing in both.

The story flags (`DERIVED_FLAG_TABLE`) are the third, implicit memory: the
game's own record of progress, observed every step.

---

## Image branch: `TileGridCNN`

`PoliwhiRL/models/CNN/GameBoy.py`. Stages, at the env's `(3, 72, 80)`:

| Stage | Layer | Output |
|---|---|---|
| stem | `Conv2d(3, 32, k=4, s=4)` — linear patchify, one vector per 8×8 Game Boy tile, no norm, no activation | `(32, 18, 20)` |
| + grid | terrain-class embedding (+ a learned "visited" vector) per step cell, added onto its 2×2 tiles | `(32, 18, 20)` |
| body | 3 × pre-activation residual block (GroupNorm → ReLU → 3×3 conv) | `(32, 18, 20)` |
| down | `Conv2d(32, 64, k=2, s=2)` → GroupNorm → ReLU — one cell per player step | `(64, 9, 10)` |
| squeeze | `Conv2d(64, 16, k=1)` → GroupNorm → ReLU | `(16, 9, 10)` |
| head | flatten → `Linear(1440, d_model)` → ReLU | `(d_model,)` |

Conv stride schedule `[4, 1, 1, 1, 2, 1]`. GroupNorm throughout, never
BatchNorm (rollout and update batch sizes differ). Pixels are divided by 255
once, in `forward`.

- **Patchify stem.** At `scaling_factor` 0.5 one tile is 4×4 scaled px, so
  `kernel == stride == 4` locks the feature grid to the game's tile grid.
  Alignment was measured: offset (0,0) on 28/28 settled frames across 10 maps;
  the camera does not clamp on small maps, so it holds indoors too.
- **2×2 down.** SCX/SCY are 0 mod 16, so each down cell reads exactly one
  metatile — one player step.
- **Flatten, not pool.** The screen is player-centred, so a cell's grid
  position is a fixed direction and distance from the player.
- **Raises rather than pads** on a side that is not a multiple of 4.
- **Terrain grid.** The ROM-decoded class per step cell (floor, grass, wall,
  water, cut tree, door, ledge by direction, NPC; see
  [environment.md](environment.md#screen-terrain-grid)) and the
  visited-this-episode bit are added onto the tiles they cover, so the body
  sees walls and doors where their pixels are. A non-env image size (small
  test frames) gets the grid resampled to its tile grid.

---

## `RAMEncoder`

`Linear(in, ram_hidden_dim) → GELU → Linear(ram_hidden_dim, d_ram) → GELU`
over the concatenation of the scalar section, the story flags, a map-id
embedding and a music-track embedding. There is no input LayerNorm: the input
is mostly sparse binary, and a per-sample norm amplified the few set flags.
Categories (map, music) are looked up rather than fed as `id/255`
magnitudes, which made neighbouring ids look alike.

---

## Auxiliary outcome head

`outcome_head` takes the trunk output at step *t* and the action taken there,
and predicts the outcome class the observation at *t*+1 reports
(`obs_layout.OUTCOME_CLASSES`: moved, bumped, turned, map changed, battle
started, script started, other). The label is free — `EventLog` derives it
from consecutive steps — and it is dense, self-supervised training signal for
exactly the affordances navigation needs: what is a wall, a door, an NPC, a
battle trigger. `PPOModel._aux_outcome_loss` adds `aux_outcome_coef` × the
cross-entropy (default 0.1) to the policy/value loss, skipping each segment's
last position and episode ends. `rollout_aux_outcome_loss` /
`rollout_aux_outcome_acc` track it per rollout.

---

## Initialisation and heads

Orthogonal init with gain `sqrt(2)` for every Linear/Conv except the heads;
embeddings `N(0, 0.25)`; `fc_actor` gain 0.01 (near-uniform initial policy);
`fc_critic` gain 1.0. The value head is applied at every segment position.

---

## Policy normalisation

There is no action mask (removed 2026-10-28; see
[environment.md](environment.md#actions)). `_normalise_base_policy` does
`nan_to_num`, falls back to uniform if the denominator is zero, and renormalises.

---

## Behaviour policy: temperature, not epsilon

`_behaviour_policy(action_probs, ram_sequence)`
(`ppo_model_implementation.py:77-118`) performs **temperature reshaping**, not
an epsilon-uniform mix:

```
shaped_clock = clock ** stuck_temperature_onset_exponent        # :114
temperature  = 1.0 + stuck_action_temperature * shaped_clock     # :115
reshaped     = probs.clamp(min=1e-10) ** (1 / T)                # :116
               then renormalised
```

`clock` is the value of `RAM_FEATURE_INDEX["stagnation_clock"]` clamped to
`[0,1]` (`:110`; the index is imported locally from
`PoliwhiRL.environment.gym_env` to avoid import-order coupling, `:97-101`). So
`T` starts at exactly `1.0` — a no-op — at `clock = 0` and climbs to
`1 + stuck_action_temperature` at `clock = 1`.

| Key | Default | Meaning | Line |
|---|---|---|---|
| `stuck_action_temperature` | `0.0` = disabled | max EXTRA temperature at full stagnation | `:39-44` |
| `stuck_temperature_onset_exponent` | `1.0` (linear); floored at `1e-6` | ramp shape — `<1.0` front-loads exploration pressure (0.5 reaches half strength at clock=0.25), `>1.0` back-loads | `:45-54` |

The rationale is in-code: the previous uniform-epsilon mix only engaged past
`clock=0.75` and capped at a 20 % uniform blend, so the first 75 % of the
stagnation budget got no extra exploration
(`ppo_model_implementation.py:80-92`). Open-world sets
`stuck_action_temperature: 5.0` (`configs/stages/open_world.json:48`).

Tests pin the semantics: `tests/test_vec_ppo_correctness.py:44`
(`stuck_action_temperature: 1.0` → `T=2` at clock=1, asserted `:193`), and
`:209-224` (the default exponent is reproduced when the key is absent; sub-linear
vs linear ramp comparison).

---

## Two stored policies, two KLs

The rollout stores **both** distributions side by side:

| Stored tensor | Semantics | Buffer | `get_data()` key |
|---|---|---|---|
| `base_probs` | normalised policy output — the distribution the **loss** is defined on | `vec_ppo_storage.py:42` | `old_base_probs` `:194` |
| `behaviour_probs` | temperature-reshaped distribution actually **sampled** from | `vec_ppo_storage.py:43` | `old_behaviour_probs` `:195-197` |

Both are needed because KL must be measured against each:
`exact_policy_kls` computes base KL and behaviour KL separately, and
`replay_policy_diagnostics` reports `base_replay_kl` / `behaviour_replay_kl`.
Both run on a fixed random subsample of `ppo_kl_segments` segments (default
64), not the whole rollout: they are full no-grad forwards repeated every
epoch, and on all segments they cost about as much as the update itself.
Shapes `(S,N,L,A)` are asserted in `tests/test_vec_ppo_memory.py`.

`exact_categorical_kl(old_probs, new_probs)` is the mean of
`sum_a p·(log p − log q)` over every batch/sequence position, using
`where(p > 0, ..., 0)` and `clamp(min=1e-10)`
(`ppo_model_implementation.py:146-152`). The update loop consumes both KLs;
see the two KL regimes in [training.md](training.md#two-kl-regimes).

---

## Entropy coefficient (model side)

`_get_entropy_coef(step)` has three ordered paths
(`ppo_model_implementation.py:286-308`):

1. **Adaptive servo override** — `adaptive = getattr(self,
   "_adaptive_entropy_coef", None)`; if not `None`, return it and ignore the
   schedule entirely (`:300-302`). Field declared `:29-33`; setter
   `set_entropy_coef(value)` normalises to `float` or `None` (`:321-327`).
2. **Anneal off** — if `ppo_entropy_anneal_enabled` is false, return the
   constant `self.entropy_coef` (`:303-304`). Both
   `configs/curriculum_base.json:10` and `configs/default_configs/ppo_settings.json:11`
   set it `false`. Rationale: free-play and open-ended stages keep a high
   exploration floor instead of freezing on an early optimum (`:294-296`).
3. **Linear decay** — `total = ppo_entropy_anneal_steps`, falling back to
   `num_rollouts`, then `1` (`:305`); `effective = max(0, step −
   _entropy_reset_offset)` (`:306`); `progress = min(effective/max(total,1),
   1.0)` (`:307`); return `entropy_coef*(1−progress) + entropy_min*progress`
   (`:308`). `entropy_coef`/`entropy_min` come from `ppo_entropy_coef`
   (`0.01`) and `ppo_entropy_coef_min` (`0.001`) (`:22-24`; values
   `ppo_settings.json:8`,`:10`).

`set_entropy_offset(offset)` rewinds the schedule via `_entropy_reset_offset`
(`:310-319`, field `:25-28`).

The entropy **term** in the loss is `-coef * mean(H(base_probs))`, computed on
the **base** policy, not the behaviour policy
(`ppo_model_implementation.py:397-406`). The old per-timestep stagnation entropy
boost was removed with the rest of the anti-stuck machinery — exploration is
driven by reward (`:397-401`).

> **The servo is inert on this branch.** Path 1 above can only fire if some
> caller writes `_adaptive_entropy_coef`, and the only writer in the repo is
> checkpoint load — see the gotcha in
> [training.md](training.md#entropy-coefficient-paths-and-two-dead-knobs).

`halve_lr_multiplier()` — a persistent LR cut floored by `ppo_lr_hard_floor`
(default `1e-5`), recomputing `_lr_multiplier` against the nominal LR and
writing `target` into every param group (`ppo_model_implementation.py:625-634`);
companion `_apply_lr_multiplier` re-applies it after each scheduler step
(`:613-620`, `step_scheduler` `:606-611`); `effective_lr()` `:622-623`. It is
called on **hard-KL rejection** (`_minibatch.py:148`; test
`tests/test_vec_ppo_correctness.py:320`).

---

## Known gaps

- **`TileGridCNN` alignment invariants are asserted on the grid, not proven on
  the emulator.** `_features` (`PoliwhiRL/models/CNN/GameBoy.py:96-105`) is split
  out of `forward` so tile isolation of the stem and translation equivariance of
  stem+body can be asserted directly; the (0,0) patch-to-tile offset figure
  quoted above is a measurement over settled frames, not a property the code
  enforces at runtime.
- **The event log's coverage is not yet measured on a live run.** How far
  back 64 slots reach depends on how often events fire (frequent house
  entries and battles fill it fastest); log a slot-age distribution before
  tuning `EVENT_SLOTS`.
- **`ppo_entropy_coef_decay` appears unused.** It is bound to a field
  (`ppo_model_implementation.py:23`) and present in
  `ppo_settings.json:9`, but `_get_entropy_coef` (`:286-308`) uses the
  **linear** formula, not the decay ratio.
- **`ppo_lr_min` vs `ppo_lr_hard_floor` are different keys**, and the
  scheduler's floor semantics (`_setup_lr_scheduler`,
  `ppo_model_implementation.py:227-245`) were not read.
- **Whether the servo can be switched on from a stage config today** — only
  `configs/curriculum_base.json:11` sets `entropy_servo_enabled` among the
  files inspected; the rest of `configs/stages/` was not exhaustively checked
  for that key.
- **Runtime shapes/dtypes on device** were not executed; all shapes come from
  the storage code and its tests.
