# -*- coding: utf-8 -*-
import io
import json
import math
import os
import pickle
import shutil
import tempfile
from collections import deque
import numpy as np
from PIL import Image
import gymnasium as gym
from gymnasium import spaces
from . import RAM
from PoliwhiRL.utils.visuals import (
    record_step,
    open_trajectory_log,
    write_trajectory_row,
)
from .rewards import Rewards, is_ram_state_valid
from .rc_ring import make_ring
from .visit_archive import VisitArchive, map_rung_id
from .domain_reward_balancer import DomainRewardBalancer
from .rom_collision import RomCollisionField
from . import obs_layout
from .event_memory import EventLog, observed_flags
from .settle import FAST_OPTIONS, ROM_SHA1, W_OPTIONS, SettleStepper, rom_sha1
from PoliwhiRL.checkpoints import (
    DERIVED_FLAG_TABLE,
    OBSERVATION_ZEROED_FLAGS,
    is_recordable_checkpoint,
)
from pyboy import PyBoy


# The observation vector's layout lives in obs_layout.py (shared with the
# model); _build_ram_vector below is the one place that fills it.
STORY_FLAGS_NUM_BYTES = 256  # Still read from RAM for bit extraction

# Derived flag table: extracted from story-flag bytes (0xDA72–0xDB71).
# Each entry is (flag_number, "feature_name"). flag_number -> byte = flag_number // 8, bit = flag_number % 8.
# When the bit is SET (1), the flag is true.
#
# All flag numbers verified against pret/pokecrystal/constants/event_flags.asm.
# Flag numbers are absolute indices into wEventFlags (0xDA72), taken
# directly from pret/pokecrystal/constants/event_flags.asm — VENDORED in
# this directory as `event_flags.asm` and parsed by the regression test
# `tests/test_event_flags.py` (which fails if any number below disagrees
# with the asm for its documented EVENT_ name).
#
# Two classes of error have bitten this table before:
#   1. `const_skip` (unused slots) — got_starter is 26, not 25.
#   2. `const_next N` jumps — the asm leaves large gaps between flag groups
#      (const_next 200, const_next 600, ...). Every flag AFTER the first jump
#      (gym leaders, rivals, legendaries, HM07 waterfall) lives at a far
#      higher index than a naive sequential count gives. This is what made
#      ~21 late-game entries off by +345/+512/+628; e.g. beat_falkner is 1213
#      not 701, rival_cherrygrove is 1726 not 1098, waterfall is 1672 not 1044.
# Both the table AND the test parser must honour const_next, or the test
# silently reproduces the same wrong numbers and passes anyway.
# Confirmed against live ROM save states (Scripts/verify_flags_from_states.py):
# after picking Cyndaquil bits 26/27 are the persistently-set ones, and at the
# post-Cherrygrove-rival state flag 1726 is SET while the old 1098 is clear.
# NOTE: EVENT_GOT_A_POKEMON_FROM_ELM (26) is *transient* — the script sets
# it then clears it — so don't use it as a goal terminal; use a persistent
# state signal (pokedex_owned) instead. See tests/test_event_flags.py for
# the feature -> EVENT_ name mapping used to validate these numbers.
_DERIVED_FLAG_TABLE = DERIVED_FLAG_TABLE

RAM_FEATURE_KEYS = obs_layout.FEATURE_KEYS
RAM_OBS_DIM = obs_layout.OBS_DIM
RAM_FEATURE_INDEX = obs_layout.FEATURE_INDEX
STAGNATION_CLOCK_RAM_IDX = RAM_FEATURE_INDEX["stagnation_clock"]
# Frames the last env step took (settle stepping, see settle.py), as
# log1p(frames) / log1p(STEP_FRAMES_SCALE), clipped to 1. Lets the policy tell
# a one-tile walk (~20 frames) from a text box or a battle turn (100s).
STEP_FRAMES_SCALE = 1200
# Way-out sense (2026-10-28): path direction (descent of the ROM-collision
# distance field, egocentric map axes) and distance, min(d, EXIT_HORIZON) /
# horizon, to the nearest door or crossable map edge leading to a map not yet
# entered this episode; zeros / 1.0 when none is reachable or during a
# script. Rewards nothing and names no route: it says where the ways out are.
EXIT_HORIZON = 256


# The policy's action set. SELECT was dropped 2026-10-28: it does nothing in
# Crystal outside item registration. The no-op ("", wait until the game next
# wants input) was dropped 2026-10-31: under settle stepping every press
# already waits for the game, so it only let the policy idle. The env still
# presses NOOP_BUTTON itself for reset()'s baseline step.
ACTIONS = ("a", "b", "left", "right", "up", "down", "start")
NOOP_BUTTON = ""

BATTLE_STATE_LABELS = {0: "none", 1: "wild", 2: "trainer"}
PLAYER_STATE_LABELS = {0: "walk", 1: "bike", 2: "skate", 4: "surf"}


def _safe_state_label(state_path):
    """Filename-safe identifier for a save-state path.

    Strips the directory and trailing ``.state`` suffix, then replaces any
    underscores so the result is one token in the underscore-separated
    PNG filename layout (keeps ``png_to_video.py``'s split-by-underscore
    sort logic intact).
    """
    if not state_path:
        return "none"
    base = os.path.basename(str(state_path))
    if base.endswith(".state"):
        base = base[: -len(".state")]
    return base.replace("_", "-") or "none"


def _battle_state_label(value):
    """Map a raw battle_type RAM value to a short filename-safe label."""
    return BATTLE_STATE_LABELS.get(int(value), f"unknown_{value}")


def _player_state_label(value):
    """Map a raw player_state RAM value to a short filename-safe label."""
    return PLAYER_STATE_LABELS.get(int(value), f"unknown_{value}")


def _extract_derived_flags(story_flags):
    """Extract individual bits from story-flag bytes as binary features.

    Parameters
    ----------
    story_flags : ndarray of shape (256,) uint8
        Raw story-flag bytes from RAM 0xDA72–0xDB71.

    Returns
    -------
    dict mapping feature name -> 0.0 or 1.0
    """
    result = {}
    for flag_num, name in _DERIVED_FLAG_TABLE:
        if flag_num in OBSERVATION_ZEROED_FLAGS:
            result[name] = 0.0
            continue
        byte_idx = flag_num // 8
        bit_idx = flag_num % 8
        bit = (story_flags[byte_idx] >> bit_idx) & 1
        result[name] = float(bit)
    return result


def _time_of_day(hour):
    """Crystal's morning (4-9), day (10-17) and night (18-3) as a one-hot."""
    hour = int(hour) % 24
    return [
        float(4 <= hour < 10),
        float(10 <= hour < 18),
        float(hour >= 18 or hour < 4),
    ]


def _build_ram_vector(
    env_vars,
    stagnation_clock=0.0,
    outcome=0,
    current_map_id=None,
    events=None,
    grid_classes=None,
    grid_visited=None,
):
    """Fill the observation vector laid out in obs_layout.py. The single
    source of truth -- env, tests and tools build the vector through this.

    ``current_map_id`` defaults to the map in ``env_vars``; the env passes 0
    to hide it (map-id dropout). ``events`` is EventLog.encode(); the grid
    arguments are RomCollisionField.screen_classes() and
    Rewards.screen_visited(). Missing pieces default to zeros ("empty" /
    "unknown")."""
    party_size, party_level, _party_hp, _party_exp = env_vars["party_info"]
    facing = int(env_vars.get("player_direction", 0))
    battle = int(env_vars["battle_type"])
    player_state = int(env_vars["player_state"])
    if battle:
        enemy_max = max(1, int(env_vars.get("enemy_max_hp", 1)))
        enemy_ratio = min(max(0, int(env_vars.get("enemy_hp", 0))) / enemy_max, 1.0)
        pp = [
            min(int(v), 64) / 64.0 for v in env_vars.get("player_move_pp", (0, 0, 0, 0))
        ]
    else:
        enemy_ratio, pp = 0.0, [0.0] * 4
    exit_sense = env_vars.get("exit_sense")
    scalars = (
        [float(facing == d) for d in (1, 2, 3, 4)]
        + [
            party_size / 6.0,
            party_level / 100.0,
            math.log1p(max(0, int(env_vars["money"]))) / math.log1p(999999),
            env_vars["pokedex_seen"] / 251.0,
            env_vars["pokedex_owned"] / 251.0,
        ]
        + [float(battle == b) for b in (0, 1, 2)]
        + [
            bin(int(env_vars["johto_badges"])).count("1") / 8.0,
            min(int(env_vars["key_items_count"]), 25) / 25.0,
            min(int(env_vars.get("pokeball_count", 0)), 99) / 99.0,
        ]
        + [
            float(player_state == 0),
            float(player_state == 1),
            float(player_state in (4, 8)),
        ]
        + _time_of_day(env_vars["game_hour"])
        + [enemy_ratio]
        + pp
        + [float(v) for v in env_vars.get("battle_identity", (0.0,) * _N_BATTLE_ID)]
        + [
            float(int(env_vars["script_byte"]) == 255),
            float(int(env_vars["ui_byte"]) == 7),
        ]
        + [float(v) for v in env_vars.get("menu_state", (0.0,) * 5)]
        + [float(v) for v in env_vars.get("party_resources", (0.0,) * 5)]
        + [
            float(stagnation_clock or 0.0),
            min(
                math.log1p(float(env_vars.get("last_step_frames", 0)))
                / math.log1p(STEP_FRAMES_SCALE),
                1.0,
            ),
        ]
        + list(exit_sense if exit_sense is not None else (0.0, 0.0, 1.0))
        + [float(int(outcome) == i) for i in range(obs_layout.N_OUTCOMES)]
        + [
            float(v)
            for v in env_vars.get("battle_block", (0.0,) * obs_layout.N_BATTLE_BLOCK)
        ]
    )
    if len(scalars) != obs_layout.N_SCALARS:
        raise AssertionError(
            f"observation scalars: built {len(scalars)}, layout has {obs_layout.N_SCALARS}"
        )
    story_flags_raw = np.asarray(env_vars["story_flags"], dtype=np.uint8)
    if story_flags_raw.size != STORY_FLAGS_NUM_BYTES:
        raise ValueError(
            f"Expected {STORY_FLAGS_NUM_BYTES} story flag bytes, got {story_flags_raw.size}"
        )
    if current_map_id is None:
        current_map_id = obs_layout.map_id(env_vars["map_bank"], env_vars["map_num"])
    out = np.zeros(obs_layout.OBS_DIM, dtype=np.float32)
    out[obs_layout.SCALARS] = scalars
    out[obs_layout.CATEGORICAL] = (
        float(current_map_id),
        float(int(env_vars["bgm_id"]) & 255),
    )
    out[obs_layout.FLAGS] = observed_flags(story_flags_raw)
    if events is not None:
        out[obs_layout.EVENTS] = events
    if grid_classes is not None:
        out[obs_layout.GRID_CLASS] = grid_classes
    if grid_visited is not None:
        out[obs_layout.GRID_VISITED] = grid_visited
    return out


_N_BATTLE_ID = 2 * len(RAM.BATTLE_TYPE_IDS) + 2


# The observation resize filter, and the single source of truth for its name.
# `get_screen_image` applies OBS_RESIZE_FILTER; OBS_RESIZE_FILTER_NAME is what
# gets recorded in info.pth's run_config and stamped into every SIL demo .npz,
# so a future filter change cannot silently leave stale demos behind. That
# corruption was real, not hypothetical: eight demo files still carried LANCZOS
# frames after the switch to BOX, and SIL feeds stored demo pixels straight
# into the network (vec_ppo_agent.py's _load_sil_demos -> ppo_model_
# implementation.py's SIL update), so they were training the policy on an
# observation distribution the env could no longer produce. See
# get_screen_image for why BOX rather than LANCZOS.
OBS_RESIZE_FILTER = Image.BOX
OBS_RESIZE_FILTER_NAME = "box"


class PyBoyEnvironment(gym.Env):
    def __init__(self, config, force_window=False):
        super().__init__()
        self.config = config
        self._is_closed = False

        self.frames_per_action = 90
        self.button_hold_frames = 15
        self._fitness = 0
        self.steps = 0
        self.done = False
        self.episode = -2
        self._last_env_vars = None
        # Phase-4 frontier archive — persistent across env.reset() so cell
        # visit counts accumulate over the whole training run. Each
        # Rewards instance (recreated on every reset) shares a reference.
        self.visit_archive = VisitArchive()
        # Cross-episode per-domain reward balancing (opt-in, off unless
        # domain_reward_balancing_enabled) — persistent across resets like
        # visit_archive, so its progress-activity tracking spans the whole
        # worker lifetime. See domain_reward_balancer.py.
        self.domain_balancer = DomainRewardBalancer(config)
        # Battle engagement/win decay counters, kept across env.reset() (which
        # recreates Rewards every episode) so repeating the same solved trainer
        # battles in a later episode stays decayed instead of re-paying full.
        self._battle_decay = {"engaged": {}, "won": {}}
        self.button = 0
        self.actions = list(ACTIONS)
        self.ignored_buttons = config["ignored_buttons"]
        self.action_space = spaces.Discrete(len(self.actions))
        # Always render: the screen image is the observation (vision key removed).
        self.render = True
        self.record = False
        self.use_episode_number = True
        self.record_folder = None
        # "images" (default, per-step PNGs via record_step — used for the
        # rare checkpoint-replay recordings where pixels are the point) or
        # "log" (lightweight per-step CSV via open_trajectory_log/
        # write_trajectory_row — used for periodic full-episode recordings,
        # whose only consumers read the position/state fields, never
        # pixels). See open_trajectory_log's docstring for the rationale.
        self.record_format = "images"
        self._record_log_fh = None
        self.current_max_steps = config["episode_length"]

        files_to_copy = [config["rom_path"], config["state_path"]]
        files_to_copy.extend(
            [
                file
                for file in config["extra_files"]
                if os.path.isfile(file) and os.path.getsize(file) > 0
            ]
        )

        self.check_files_exist(files_to_copy)

        self.paths = list(files_to_copy)
        self.state_path = self.paths[1]
        self._next_episode_seeded = bool(config.get("episode_seeded", False))

        with open(self.state_path, "rb") as state_file:
            state_content = state_file.read()
        self.state_bytes_content = state_content

        # Copy ROM (and any sidecars) into a per-instance temp dir so PyBoy's
        # .ram/.rtc writes don't mutate the canonical files in emu_files/.
        self._tmpdir = tempfile.TemporaryDirectory(prefix="poliwhirl_emu_")
        rom_dst = os.path.join(self._tmpdir.name, os.path.basename(self.paths[0]))
        shutil.copy(self.paths[0], rom_dst)
        for extra in files_to_copy[2:]:
            shutil.copy(extra, os.path.join(self._tmpdir.name, os.path.basename(extra)))
        self.paths[0] = rom_dst

        try:
            self.pyboy = PyBoy(
                self.paths[0],
                window="null" if not force_window else "SDL2",
                sound_emulated=False,
            )
        except Exception:
            self._tmpdir.cleanup()
            raise
        self.pyboy.rtc_lock_experimental(True)
        self.pyboy.set_emulation_speed(0)
        # Settle stepping (settle.py) unless the config asks for the fixed
        # frame-skip or the ROM isn't the build its hook addresses belong to.
        self._stepper = None
        if config.get("step_mode", "settle") == "settle":
            if rom_sha1(self.paths[0]) == ROM_SHA1:
                self._stepper = SettleStepper(
                    self.pyboy,
                    hold=self.button_hold_frames,
                    cap=int(config.get("settle_frame_cap", 1200)),
                )
            else:
                print(
                    "[env] ROM is not pokecrystal 1.0; settle stepping off, fixed frame-skip"
                )
        # Instant text + battle scene off, re-asserted every step (the agent
        # can reach the OPTION menu). None leaves the save's options alone.
        self._game_options = config.get("game_options_byte", FAST_OPTIONS)
        self.last_step_frames = 0
        self.ram = RAM.RAMManagement(self.pyboy, self.paths[0])
        # Egocentric ground-truth walkability field, decoded from this ROM copy.
        self._collision_field = RomCollisionField(self.paths[0])
        self._event_log = EventLog()
        # Map-id dropout: the fraction of steps whose observation hides the
        # current map id (event-memory slots keep theirs). Forces the policy to
        # recognise where it is from the screen instead of keying a memorised
        # route on the id.
        self._map_id_dropout = float(config.get("map_id_dropout", 0.0))
        self._obs_rng = np.random.default_rng()
        # Path-sense fallback for the frontier direction: when the local
        # window reads no gradient (a fully walked region), point down the
        # run-frontier distance field instead (see _run_frontier).
        # Run-frontier distance field (2026-10-28). A "frontier" cell is one
        # NOT visited this episode that honest episodes rarely reach
        # (VisitArchive.honest_reach_rate < run_frontier_rare_rate) — early in
        # a run that is any unvisited cell, later it is the run's real edge
        # (e.g. past the Route 30 gap), not the crumbs left unwalked around
        # well-trodden towns. The field is the ROM-collision path distance to
        # the nearest such cell; it feeds the path-sense direction, a distance
        # observation and a potential-based reward (Rewards). Stationary NPCs
        # block it and are remembered for the episode — the sprites plugging
        # a gap are only loaded near the gap — until a story flag fires and
        # the world may have changed.
        self._run_frontier_enabled = bool(config.get("run_frontier_enabled", False))
        self._run_frontier_rare_rate = float(config.get("run_frontier_rare_rate", 0.15))
        self._run_frontier_max_nodes = int(config.get("run_frontier_max_nodes", 8000))
        # Learned unreachability: a frontier cell the player has walked up to
        # this many separate times this episode without ever entering stops
        # being a target until the next story flag fires. 0 disables. See
        # _note_frontier_approaches.
        self._run_frontier_retire_after = int(
            config.get("run_frontier_retire_approaches", 0)
        )
        self._reset_run_frontier()

        # Go-Explore frontier snapshot capture (opt-in via goexplore_enabled).
        # When on, the env writes a PyBoy save-state the first time an episode
        # enters a map the run has RARELY seen (run-wide episode-entry count
        # <= goexplore_capture_map_count_max) so the agent can later RESTART
        # episodes from that frontier and explore beyond it (VecPPOAgent curates
        # the pool and seeds workers). Self-advancing: as a frontier map's count
        # climbs it stops qualifying and the next-rarest map becomes the target.
        # Reward re-pay is suppressed for free by reset()'s no-op baseline step,
        # so a seeded restart pays only for territory beyond the seed.
        self._goexplore_enabled = bool(config.get("goexplore_enabled", False))
        # Capture granularity. "map": snapshot on first entry to a rarely-seen
        # MAP (coarse — seeds always land at a map's entrance). "cell": snapshot
        # newly-discovered rare CELLS (the frontier EDGE), so seeding returns the
        # agent to the perimeter of explored territory and a few steps can cross
        # the next choke point — the exit from a pocket a map-entrance seed can
        # never reach. Cell mode caps captures/episode to bound disk.
        self._goexplore_granularity = config.get("goexplore_capture_granularity", "map")
        self._goexplore_map_count_max = int(
            config.get("goexplore_capture_map_count_max", 100)
        )
        self._goexplore_cell_count_max = int(
            config.get("goexplore_capture_cell_count_max", 3)
        )
        self._goexplore_max_captures_per_ep = int(
            config.get("goexplore_max_captures_per_episode", 3)
        )
        self._goexplore_max_progress_captures_per_ep = int(
            config.get("goexplore_max_progress_captures_per_episode", 2)
        )
        # Flag-state Go-Explore: snapshot a "verge of the next event" state
        # whenever a RARE event flag (run-wide fire count <= flag_count_max)
        # fires, so seeding returns the agent to just-past-a-rare-event for
        # repeated attempts — the interaction analogue of cell-mode capture.
        # Additive to map/cell capture; independent on/off switch.
        self._goexplore_flag_capture = bool(config.get("goexplore_flag_capture", False))
        self._goexplore_flag_count_max = int(config.get("goexplore_flag_count_max", 3))
        self._goexplore_precheckpoint_capture = bool(
            config.get("goexplore_precheckpoint_capture", False)
        )
        self._goexplore_precheckpoint_interval = max(
            1, int(config.get("goexplore_precheckpoint_interval", 16))
        )
        self._goexplore_precheckpoint_buffer_size = max(
            1, int(config.get("goexplore_precheckpoint_buffer_size", 4))
        )
        # Recovery path for a legacy/resumed checkpoint whose curated pool was
        # not persisted. Each worker may recapture each durable checkpoint once,
        # even when its historical count exceeds the normal rarity threshold.
        self._goexplore_rearm_checkpoint_capture = bool(
            config.get("goexplore_rearm_checkpoint_capture", False)
        )
        self._rearmed_checkpoint_flags = set()
        # "Caught" capture: snapshot when the party GROWS to a new size (>= 2,
        # i.e. the agent has caught/received a Pokemon beyond its starter), so
        # seeding relaunches workers from a post-catch state. That gives the
        # fragile just-learned catching behaviour training time AND puts the
        # agent in states where it has a second Pokemon to learn to SWITCH to
        # in battle — without ever rewarding the ball-throw directly. Additive
        # to map/cell/flag capture; independent switch.
        self._goexplore_catch_capture = bool(
            config.get("goexplore_catch_capture", False)
        )
        self._goexplore_catch_party_min = int(
            config.get("goexplore_catch_party_min", 2)
        )
        self._goexplore_snapshot_dir = config.get("goexplore_snapshot_dir")
        self._frontier_capture_seq = 0
        self._frontier_captures = []
        self._captured_maps_this_episode = set()
        self._captured_cells_this_episode = set()
        self._captured_flags_this_episode = set()
        self._captured_party_milestones_this_episode = set()
        # A rare event flag fired but we haven't yet reached a clean in-control
        # frame to snapshot it at: (bit, run_wide_count), or None.
        self._pending_flag_capture = None
        self._frontier_capture_count_this_episode = 0
        self._progress_capture_count_this_episode = 0
        self._precheckpoint_states = deque(
            maxlen=self._goexplore_precheckpoint_buffer_size
        )
        # Reverse-curriculum capture (2026-10-25, opt-in). In HONEST episodes
        # keep a sparse ring of clean in-memory save-states (one every
        # reverse_curriculum_interval steps, the newest
        # reverse_curriculum_buffer_size of them). When a durable checkpoint
        # the agent is currently targeting (VisitArchive.rc_targets — the
        # earliest unreliable rung) fires, every buffered state is written out
        # tagged with its rank before the fire (1 = newest). The agent then
        # seeds episodes from rank k, widening k as seeded success at that
        # distance rises (Salimans & Chen 2018's "start near the end of a
        # demonstration and move backwards"), so practice concentrates on the
        # segment the honest policy actually fails. Targets may also be
        # frontier rungs (see VecPPOAgent._update_competence): a checkpoint or
        # a first entry into a map that only seeded play has reached. Those
        # rings come from seeded episodes too — the states are real play, and
        # seeded play is the only place they exist yet.
        self._rc_enabled = bool(config.get("reverse_curriculum_enabled", False))
        self._rc_interval = max(1, int(config.get("reverse_curriculum_interval", 512)))
        # Linear (pre-v8) or log-spaced ring; see rc_ring.py.
        self._rc_states = make_ring(config)
        # A due ring slot that lands in a battle or script is deferred to
        # the next clean step instead of dropped (v8 plan I1). Dropping it
        # left 1024-5632-step gaps in v7's RC trajectories, worst in the
        # battle- and dialogue-heavy segments RC exists to practise.
        self._rc_slot_pending = False
        # Priced trainer milestones (story_milestones type "trainer") count as
        # reverse-curriculum fires too (v8 plan I2).
        self._rc_milestone_rungs = bool(
            config.get("reverse_curriculum_milestone_rungs", False)
        )
        self._rc_captured_flags_this_episode = set()
        self._rc_maps_seen_this_episode = set()
        if self._goexplore_enabled and self._goexplore_snapshot_dir:
            os.makedirs(self._goexplore_snapshot_dir, exist_ok=True)

        self.reset()

    def get_state_bytes(self):
        return io.BytesIO(self.state_bytes_content)

    def set_state_path(self, path, episode_seeded=False):
        """Swap in a new save-state. Takes effect on the next reset() so
        the current episode finishes normally. Used by VecPyBoyEnv for
        per-episode state cycling across a pool of save-states.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"State file not found: {path}")
        with open(path, "rb") as f:
            self.state_bytes_content = f.read()
        self.state_path = path
        self._next_episode_seeded = bool(episode_seeded)

    def get_frontier_captures(self):
        """Frontier save-states captured during the current episode (Go-Explore).
        Each entry is {path, map_count, bank, num, x, y, kind[, flag]}. The vec
        worker reports these in terminal_info; the agent curates them into its
        frontier pool."""
        return list(self._frontier_captures)

    def _save_frontier_state(
        self,
        env_vars,
        count,
        kind,
        flag=None,
        party_size=None,
        state_bytes=None,
        extra=None,
    ):
        """Write a PyBoy save-state for the current frame and append a capture
        record. ``kind`` is "map"/"cell"/"flag"/"party"; ``flag`` is the
        event-flag bit for flag captures, ``party_size`` the party count for
        "party" (caught) captures. Returns True on success."""
        bank, num = int(env_vars["map_bank"]), int(env_vars["map_num"])
        x, y = int(env_vars["X"]), int(env_vars["Y"])
        if kind == "checkpoint":
            tag = f"pre_f{int(flag)}"
        elif kind == "rc":
            tag = f"rc_f{int(flag)}_k{int((extra or {}).get('rc_rank', 0))}"
        elif kind == "flag":
            tag = f"f{int(flag)}"
        elif kind == "party":
            tag = f"p{int(party_size)}team"
        else:
            tag = f"c{int(count)}"
        fname = (
            f"fr_p{os.getpid()}_{self._frontier_capture_seq}_b{bank}_m{num}_{tag}.state"
        )
        self._frontier_capture_seq += 1
        path = os.path.join(self._goexplore_snapshot_dir, fname)
        try:
            with open(path, "wb") as f:
                if state_bytes is None:
                    self.pyboy.save_state(f)
                else:
                    f.write(state_bytes)
        except Exception:
            return False
        cap = {
            "path": path,
            "map_count": int(count),
            "bank": bank,
            "num": num,
            "x": x,
            "y": y,
            "kind": kind,
        }
        if flag is not None:
            cap["flag"] = int(flag)
        if party_size is not None:
            cap["party_size"] = int(party_size)
        if extra:
            cap.update(extra)
        self._frontier_captures.append(cap)
        return True

    def _maybe_buffer_rc_state(self):
        """Ring-buffer a clean save-state every reverse_curriculum_interval
        steps, only while the agent has targets. Seeded episodes buffer too;
        the agent decides which of their captures it keeps."""
        if not (
            self._rc_enabled
            and self._goexplore_snapshot_dir
            and self.visit_archive.rc_targets()
        ):
            return
        if self.steps % self._rc_interval == 0:
            self._rc_slot_pending = True
        if not self._rc_slot_pending:
            return
        env_vars = self._last_env_vars
        if not env_vars or not is_ram_state_valid(env_vars):
            return
        if env_vars.get("script_active", False) or int(env_vars.get("battle_type", 0)):
            return
        state = io.BytesIO()
        try:
            self.pyboy.save_state(state)
        except Exception:
            return
        self._rc_states.append(
            {
                "state_bytes": state.getvalue(),
                "step": int(self.steps),
                "env_vars": {
                    "map_bank": int(env_vars["map_bank"]),
                    "map_num": int(env_vars["map_num"]),
                    "X": int(env_vars["X"]),
                    "Y": int(env_vars["Y"]),
                },
            }
        )
        self._rc_slot_pending = False

    def _maybe_capture_reverse_curriculum(self):
        """On a targeted rung's fire (checkpoint flag, or first entry into a
        map this episode), persist the buffered ring (newest = rank 1) as
        kind="rc" captures for the agent."""
        if not self._rc_enabled:
            return
        fired = [int(b) for b in self.reward_calculator.checkpoint_fires()]
        if getattr(self, "_rc_milestone_rungs", False):
            fired += [int(r) for r in self.reward_calculator.milestone_fires()]
        env_vars = self._last_env_vars
        if env_vars and is_ram_state_valid(env_vars):
            rung = map_rung_id(env_vars["map_bank"], env_vars["map_num"])
            # Marked before the early returns below: the start map (and any
            # map entered before the ring has a state) is never a "fire".
            if rung not in self._rc_maps_seen_this_episode:
                self._rc_maps_seen_this_episode.add(rung)
                if self.steps > 1:
                    fired.append(rung)
        if not (self._goexplore_snapshot_dir and self._rc_states and fired):
            return
        targets = self.visit_archive.rc_targets()
        for bit in fired:
            if bit not in targets or bit in self._rc_captured_flags_this_episode:
                continue
            self._rc_captured_flags_this_episode.add(bit)
            for rank, buffered in enumerate(reversed(self._rc_states), start=1):
                self._save_frontier_state(
                    buffered["env_vars"],
                    0,
                    kind="rc",
                    flag=bit,
                    state_bytes=buffered["state_bytes"],
                    extra={
                        "rc_rank": int(rank),
                        "rc_distance": int(self.steps - buffered["step"]),
                    },
                )

    def _maybe_buffer_precheckpoint_state(self):
        """Keep sparse clean in-memory states for a later checkpoint trigger.

        Saving periodically to ``BytesIO`` avoids per-step disk I/O. When a
        durable checkpoint subsequently fires, the newest preceding state is
        persisted so seeded training must reproduce the trigger rather than
        starting after it.
        """
        if not (
            self._goexplore_enabled
            and self._goexplore_precheckpoint_capture
            and self._goexplore_snapshot_dir
            and self.steps % self._goexplore_precheckpoint_interval == 0
        ):
            return
        env_vars = self._last_env_vars
        if not env_vars or not is_ram_state_valid(env_vars):
            return
        if env_vars.get("script_active", False) or int(env_vars.get("battle_type", 0)):
            return
        state = io.BytesIO()
        try:
            self.pyboy.save_state(state)
        except Exception:
            return
        self._precheckpoint_states.append(
            {
                "state_bytes": state.getvalue(),
                "env_vars": {
                    "map_bank": int(env_vars["map_bank"]),
                    "map_num": int(env_vars["map_num"]),
                    "X": int(env_vars["X"]),
                    "Y": int(env_vars["Y"]),
                },
            }
        )

    def _maybe_capture_frontier(self, env_vars):
        """Save a PyBoy save-state at the run's frontier this step. Three modes,
        composable:
          * "map":  once per rarely-seen (bank, num) per episode.
          * "cell": at newly-discovered rare CELLS (the frontier edge), deduped
            per cell per episode.
          * flag-state (``goexplore_flag_capture``): when a RARE event flag
            fires, latch it and snapshot at the next clean in-control frame — a
            walkable "verge of the next event" state. The latch lets the flag
            fire mid-cutscene (where NPC/story flags are set) while the snapshot
            is still a valid non-scripted frame.
        Map/cell captures are gated on a valid, non-scripted RAM frame so we
        never snapshot a mid-warp/cutscene transient; all captures share the
        per-episode budget ``goexplore_max_captures_per_episode``."""
        if not self._goexplore_enabled or not self._goexplore_snapshot_dir:
            return

        # A durable checkpoint is captured from the newest clean state BEFORE
        # it fired. This replaces the corresponding post-event flag snapshot.
        if getattr(self, "_goexplore_precheckpoint_capture", False) and getattr(
            self, "_precheckpoint_states", None
        ):
            event_counts = dict(self.reward_calculator.event_fires())
            for bit in self.reward_calculator.checkpoint_fires():
                if bit in self._captured_flags_this_episode or getattr(
                    self, "_progress_capture_count_this_episode", 0
                ) >= getattr(
                    self,
                    "_goexplore_max_progress_captures_per_ep",
                    self._goexplore_max_captures_per_ep,
                ):
                    continue
                buffered = self._precheckpoint_states[-1]
                if self._save_frontier_state(
                    buffered["env_vars"],
                    event_counts.get(bit, 0),
                    kind="checkpoint",
                    flag=bit,
                    state_bytes=buffered["state_bytes"],
                ):
                    self._captured_flags_this_episode.add(int(bit))
                    self._progress_capture_count_this_episode = (
                        getattr(self, "_progress_capture_count_this_episode", 0) + 1
                    )

        # Latch a rare event flag the instant it fires (reward calc already ran
        # this step in _calculate_fitness, so _last_step_event_fires is current).
        if self._goexplore_flag_capture:
            candidates = list(
                self.reward_calculator.rare_event_fires(self._goexplore_flag_count_max)
            )
            if getattr(self, "_goexplore_rearm_checkpoint_capture", False):
                candidates.extend(
                    (int(bit), int(n))
                    for bit, n in (
                        self.reward_calculator.event_fires()
                        if hasattr(self.reward_calculator, "event_fires")
                        else []
                    )
                    if is_recordable_checkpoint(bit)
                    and int(bit)
                    not in getattr(self, "_rearmed_checkpoint_flags", set())
                )
            seen_candidates = set()
            for bit, n in candidates:
                if bit in seen_candidates:
                    continue
                seen_candidates.add(bit)
                if bit in self._captured_flags_this_episode:
                    continue
                if (
                    self._pending_flag_capture is None
                    and bit not in self._captured_flags_this_episode
                ):
                    self._pending_flag_capture = (int(bit), int(n))
                    break

        valid = is_ram_state_valid(env_vars) and not env_vars.get(
            "script_active", False
        )

        # Flag-state capture: snapshot the pending rare-flag state once we're on
        # a clean frame.
        if (
            self._goexplore_flag_capture
            and self._pending_flag_capture is not None
            and valid
        ):
            bit, n = self._pending_flag_capture
            if (
                bit not in self._captured_flags_this_episode
                and self._frontier_capture_count_this_episode
                < self._goexplore_max_captures_per_ep
                and self._save_frontier_state(env_vars, n, kind="flag", flag=bit)
            ):
                self._captured_flags_this_episode.add(bit)
                if getattr(self, "_goexplore_rearm_checkpoint_capture", False):
                    self._rearmed_checkpoint_flags.add(bit)
                self._frontier_capture_count_this_episode += 1
            self._pending_flag_capture = None

        if not valid:
            return
        bank, num = int(env_vars["map_bank"]), int(env_vars["map_num"])
        x, y = int(env_vars["X"]), int(env_vars["Y"])

        # "Caught" capture: snapshot once per new party-size milestone (>= the
        # configured minimum), independent of map/cell granularity. Shares the
        # per-episode capture budget. Deduped per party-size per episode so a
        # single catch snapshots once, not every subsequent step.
        if self._goexplore_catch_capture:
            party_size = int(env_vars["party_info"][0])
            if (
                party_size >= self._goexplore_catch_party_min
                and party_size not in self._captured_party_milestones_this_episode
                and getattr(self, "_progress_capture_count_this_episode", 0)
                < getattr(
                    self,
                    "_goexplore_max_progress_captures_per_ep",
                    self._goexplore_max_captures_per_ep,
                )
                and self._save_frontier_state(
                    env_vars, party_size, kind="party", party_size=party_size
                )
            ):
                self._captured_party_milestones_this_episode.add(party_size)
                self._progress_capture_count_this_episode = (
                    getattr(self, "_progress_capture_count_this_episode", 0) + 1
                )

        if self._goexplore_granularity == "cell":
            if (
                self._frontier_capture_count_this_episode
                >= self._goexplore_max_captures_per_ep
            ):
                return
            cell = self.visit_archive.cell_key(bank, num, x, y)
            if cell in self._captured_cells_this_episode:
                return
            count = self.visit_archive.count(bank, num, x, y)
            if count > self._goexplore_cell_count_max:
                return
            self._captured_cells_this_episode.add(cell)
            self._frontier_capture_count_this_episode += 1
            self._save_frontier_state(env_vars, count, kind="cell")
        else:  # "map"
            if (
                self._frontier_capture_count_this_episode
                >= self._goexplore_max_captures_per_ep
            ):
                return
            map_key = (bank, num)
            if map_key in self._captured_maps_this_episode:
                return
            count = self.visit_archive.map_count(bank, num)
            if count > self._goexplore_map_count_max:
                return
            self._captured_maps_this_episode.add(map_key)
            self._frontier_capture_count_this_episode += 1
            self._save_frontier_state(env_vars, count, kind="map")

    def replay_actions(self, actions):
        """Walk the env forward by replaying a sequence of actions.

        Used by eval/debug/exploration tooling (model_evaluator.py,
        debug_evaluator.py, random_walker.py) to warm-start a run from a
        captured action trajectory before observing/recording — NOT used
        by the training path (the vec worker never calls this; training
        always starts each stage from the configured save-state). The
        actions are executed without storing transitions; rewards accrued
        during replay are not counted toward anything.

        Progress state preserved across the replay boundary:

            - PyBoy memory is at the post-replay position.
            - Rewards.N_goals and pokedex_seen/owned reflect what was
              triggered during replay (so the RAM-vector progress counters
              are continuous).
            - Rewards.explored_tiles is preserved so re-walking
              replay-visited tiles doesn't pay a fresh exploration bonus.
            - The set of (map_bank, map_num) the replay touched is seeded
              into Rewards.explored_maps after start_new_episode, so the
              new_map bonus can't pay for maps the replay already explored.

        Flags already set at the post-replay state do NOT fire — only
        fresh 0→1 transitions during the training portion count.
        """
        if not actions:
            return self.get_observation()
        replay_maps = set()
        replay_cells = set()
        for a in actions:
            self._handle_action(int(a))
            self._calculate_fitness()
            env_vars = self.ram.get_variables()
            map_key = (int(env_vars["map_bank"]), int(env_vars["map_num"]))
            replay_maps.add(map_key)
            # Collect quantised cells so the (per-episode) frontier novelty
            # bonus doesn't fire on step 1 for cells the replay already
            # visited.
            replay_cells.add(
                self.visit_archive.cell_key(
                    env_vars["map_bank"],
                    env_vars["map_num"],
                    env_vars["X"],
                    env_vars["Y"],
                )
            )
        # Clear per-episode counters, then seed explored_maps with the
        # maps the replay walked through so the new_map bonus only pays
        # for maps the training segment genuinely discovers. Also seed
        # frontier cells so step 1 reward is clean.
        self.reward_calculator.start_new_episode()
        self.reward_calculator.seed_explored_maps(replay_maps)
        for cell in replay_cells:
            self.reward_calculator._novel_cells_this_episode.add(cell)
        # Seed the GoalsManager's map tracker so maps_visited goal credits
        # replay progress and is consistent with new_map_reward.
        self.reward_calculator.goals.seed_seen_maps(replay_maps)
        self.steps = 0
        self._fitness = 0
        self.done = False
        return self.get_observation()

    def check_files_exist(self, files):
        for file in files:
            if not os.path.isfile(file):
                raise FileNotFoundError(f"File {file} not found.")

    def enable_render(self):
        self.render = True

    def _handle_action(self, action):
        self._press(self.actions[action])

    def _press(self, button):
        """Advance the emulator one step pressing ``button`` (NOOP_BUTTON for
        none). Not limited to the policy's action set."""
        self.button = button
        press = button if button and button not in self.ignored_buttons else None
        if self._game_options is not None:
            self.pyboy.memory[W_OPTIONS] = int(self._game_options)
        if self._stepper is not None:
            self.last_step_frames = self._stepper.step(press, self.render)
        else:
            # button(delay=) only queues the release; the hold frames are part
            # of the tick, so every step is frames_per_action frames.
            if press:
                self.pyboy.button(press, delay=self.button_hold_frames)
            self.pyboy.tick(self.frames_per_action, self.render)
            self.last_step_frames = self.frames_per_action
        self.steps += 1

    def step(self, action):
        return self.step_button(self.actions[action])

    def step_button(self, button):
        """``step`` by button name. Accepts NOOP_BUTTON, which the policy's
        action set no longer has: replays (tools/llm_agent) use it for the
        reset baseline press recorded at a run-resume boundary."""
        self._maybe_buffer_precheckpoint_state()
        self._maybe_buffer_rc_state()
        self._press(button)
        self._calculate_fitness()
        if self._goexplore_enabled:
            self._maybe_capture_frontier(self._last_env_vars)
        self._maybe_capture_reverse_curriculum()
        observation = self.get_observation()

        if self.record:
            self.save_step_img_data(
                self.record_folder, outdir=self.config["record_path"]
            )

        truncated = bool(self.reward_calculator.truncated)
        return observation, self._fitness, self.done, truncated

    def output_shape(self):
        """Image observation shape (C, H, W)."""
        return self.get_screen_image().shape

    def ram_observation_shape(self):
        return (RAM_OBS_DIM,)

    def get_screen_size(self):
        return self.get_screen_image().shape

    def enable_record(self, folder, use_episode_number=True, record_format="images"):
        self.use_episode_number = use_episode_number
        self.record = True
        self.record_folder = folder
        self.record_format = record_format
        # The log format never reads pixels, so skip the render cost that
        # the image format needs (pyboy.tick's render flag) entirely.
        if record_format == "images":
            self.enable_render()

    def _calculate_fitness(self):
        env_vars = self.ram.get_variables()
        if self._run_frontier_enabled:
            env_vars["run_frontier_distance"] = self._run_frontier(
                self.reward_calculator, env_vars
            )[0]
        self._last_env_vars = env_vars
        self._fitness, reward_done = self.reward_calculator.calculate_reward(
            env_vars, self.button
        )
        if reward_done:
            self.done = True

    def get_observation(self):
        """Multi-modal observation dict {"image": ndarray, "ram": ndarray}.

        The image is the rendered screen for the CNN. The RAM vector packs
        position, party state, goal target, and exploration summary for the
        policy to condition on directly.
        """
        image = self.get_screen_image()
        rc = self.reward_calculator
        env_vars = self.ram.get_variables()
        env_vars["last_step_frames"] = self.last_step_frames
        env_vars["exit_sense"] = self._exit_sense(rc, env_vars)
        outcome = self._event_log.observe(
            env_vars,
            self.button,
            self.steps,
            {"whiteouts": rc.whiteouts, "heals": rc._episode_heals},
            valid=is_ram_state_valid(env_vars),
        )
        current_map_id = None
        if self._map_id_dropout > 0.0 and self._obs_rng.random() < self._map_id_dropout:
            current_map_id = (
                0  # hidden: the policy has to place itself from what it sees
            )
        ram = _build_ram_vector(
            env_vars,
            stagnation_clock=rc.stagnation_fraction(),
            outcome=outcome,
            current_map_id=current_map_id,
            events=self._event_log.encode(self.steps),
            grid_classes=self._collision_field.screen_classes(
                self.pyboy.memory,
                env_vars,
                npc_tiles=env_vars.get("npc_tiles", ()),
            ),
            grid_visited=rc.screen_visited(
                env_vars,
                obs_layout.GRID_ROWS,
                obs_layout.GRID_COLS,
                obs_layout.GRID_PLAYER_ROW,
                obs_layout.GRID_PLAYER_COL,
            ),
        )
        return {"image": image, "ram": ram}

    def _exit_sense(self, rc, env_vars):
        """(dir_x, dir_y, distance) to the nearest way into a map not yet
        entered this episode — see _EXIT_KEYS. The field is cached until a
        map is newly entered, the remembered NPC blockers change, or the
        player leaves its region (it covers every cell reachable across
        same-tileset connections, so walking within it costs nothing)."""
        if env_vars.get("script_active", False) or not is_ram_state_valid(env_vars):
            return None
        node = (
            (int(env_vars["map_bank"]), int(env_vars["map_num"])),
            int(env_vars["X"]),
            int(env_vars["Y"]),
        )
        explored = rc.explored_maps
        key = (
            len(explored),
            self._rf_epoch,
            sum(len(c) for c in self._rf_blockers.values()),
        )
        field = self._exit_field
        if field is None or key != self._exit_key or node not in field[1]:
            cf = self._collision_field
            exits = {}

            def is_target(b, n, x, y):
                if (b, n) not in explored:
                    return True  # crossed a map edge into a new map
                cells = exits.get((b, n))
                if cells is None:
                    cells = exits[(b, n)] = {
                        (wx, wy)
                        for wx, wy, g, m in cf.usable_warps(self.pyboy.memory, b, n)
                        if (g, m) not in explored
                    }
                return (x, y) in cells

            blocked = {
                (mp, x, y) for mp, cells in self._rf_blockers.items() for x, y in cells
            }
            field = cf.distance_field(
                self.pyboy.memory,
                env_vars,
                is_target,
                blocked=blocked,
                max_nodes=self._run_frontier_max_nodes,
            )
            self._exit_field, self._exit_key = field, key
        if field is None or field[0].get(node) is None:
            return None
        dist = field[0][node]
        direction = RomCollisionField.descent_direction(field, node) or [0.0, 0.0]
        return (
            float(direction[0]),
            float(direction[1]),
            min(dist, EXIT_HORIZON) / EXIT_HORIZON,
        )

    def _reset_run_frontier(self):
        self._exit_field = None
        self._exit_key = None
        self._rf_key = None
        self._rf_field = None
        self._rf_blockers = {}
        self._rf_epoch = 0
        self._rf_rare = {}
        self._reset_frontier_retirement()

    def _reset_frontier_retirement(self):
        self._rf_approaches = {}
        self._rf_retired = set()
        self._rf_adjacent = set()

    def _run_frontier_target(self, rc):
        visited = rc._ever_visited_cells_this_episode
        cell_key = self.visit_archive.cell_key
        rare = self._rf_rare
        retired = self._rf_retired
        threshold = self._run_frontier_rare_rate
        archive = self.visit_archive

        def is_target(b, n, x, y):
            cell = cell_key(b, n, x, y)
            if cell in visited or cell in retired:
                return False
            # Rarity is frozen per episode (first look) so the potential stays
            # a function of state even when the archive is re-broadcast.
            hit = rare.get(cell)
            if hit is None:
                hit = rare[cell] = archive.honest_reach_rate(b, n, x, y) < threshold
            return hit

        return is_target

    def _update_npc_blockers(self, rc, env_vars):
        """Remember stationary NPC cells per map for this episode. Forget a
        remembered blocker once the player is close enough that it would be
        loaded if it were still there, and forget them all when a story flag
        fires (the world may have changed). Returns True if the set changed."""
        epoch = len(rc.flag_fire_step_log)
        changed = False
        if epoch != self._rf_epoch:
            self._rf_epoch = epoch
            changed = bool(self._rf_blockers) or bool(self._rf_retired)
            self._rf_blockers = {}
            self._reset_frontier_retirement()
        mp = (int(env_vars["map_bank"]), int(env_vars["map_num"]))
        px, py = int(env_vars["X"]), int(env_vars["Y"])
        live = {
            (x, y) for x, y, moving in env_vars.get("npc_objects", ()) if not moving
        }
        known = self._rf_blockers.setdefault(mp, set())
        for cell in list(known):
            if cell not in live and abs(cell[0] - px) <= 3 and abs(cell[1] - py) <= 3:
                known.discard(cell)
                changed = True
        if not live <= known:
            known |= live
            changed = True
        return changed

    def _note_frontier_approaches(self, node, is_target):
        """Count arrivals beside each frontier cell; retire one approached
        run_frontier_retire_approaches times without being entered.

        An arrival is the step a cell becomes 4-adjacent to the player after
        not being adjacent, so standing still or walking along its edge
        counts once. A cell that keeps being approached and never entered
        is one the game will not let the player into (a scripted push-back,
        an NPC that steps into the way, a ledge facing the wrong way). Names
        no map or tile: it is the field learning, within the episode, which
        frontier is not reachable from here. Script steps never reach this
        (_run_frontier returns first), so a push-back separates arrivals."""
        if self._run_frontier_retire_after <= 0:
            return
        (b, n), px, py = node
        cell_key = self.visit_archive.cell_key
        here = cell_key(b, n, px, py)
        adjacent = set()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = px + dx, py + dy
            if x < 0 or y < 0:
                continue
            cell = cell_key(b, n, x, y)
            if cell != here and is_target(b, n, x, y):
                adjacent.add(cell)
        for cell in adjacent - self._rf_adjacent:
            count = self._rf_approaches[cell] = self._rf_approaches.get(cell, 0) + 1
            if count >= self._run_frontier_retire_after:
                self._rf_retired.add(cell)
        self._rf_adjacent = adjacent - self._rf_retired

    def _run_frontier(self, rc, env_vars):
        """(distance, field, player_node) for the run-frontier distance field.
        distance is None when no frontier cell is reachable or the field is
        unavailable (scripted overlay, unreadable RAM). Cached until the
        player leaves the field's region, a cell is newly visited, or the
        remembered NPC blockers change."""
        if env_vars.get("script_active", False) or not is_ram_state_valid(env_vars):
            return None, None, None
        node = (
            (int(env_vars["map_bank"]), int(env_vars["map_num"])),
            int(env_vars["X"]),
            int(env_vars["Y"]),
        )
        blockers_changed = self._update_npc_blockers(rc, env_vars)
        is_target = self._run_frontier_target(rc)
        self._note_frontier_approaches(node, is_target)
        key = (len(rc._ever_visited_cells_this_episode), len(self._rf_retired))
        field = self._rf_field
        if (
            field is None
            or blockers_changed
            or key != self._rf_key
            or node not in field[1]
        ):
            blocked = {
                (mp, x, y) for mp, cells in self._rf_blockers.items() for x, y in cells
            }
            field = self._collision_field.distance_field(
                self.pyboy.memory,
                env_vars,
                is_target,
                blocked=blocked,
                max_nodes=self._run_frontier_max_nodes,
            )
            self._rf_field, self._rf_key = field, key
        if field is None:
            return None, None, node
        return field[0].get(node), field, node

    def reset(self):
        self.button = 0
        self.done = False
        self.record = False
        self.record_folder = None
        if self._record_log_fh is not None:
            self._record_log_fh.close()
            self._record_log_fh = None
        self.pyboy.load_state(self.get_state_bytes())
        reward_config = dict(self.config)
        reward_config["episode_seeded"] = self._next_episode_seeded
        self.reward_calculator = Rewards(
            reward_config,
            visit_archive=self.visit_archive,
            domain_balancer=self.domain_balancer,
            battle_decay=self._battle_decay,
        )
        self._fitness = 0
        self._frontier_captures = []
        self._captured_maps_this_episode = set()
        self._captured_cells_this_episode = set()
        self._captured_flags_this_episode = set()
        self._captured_party_milestones_this_episode = set()
        self._pending_flag_capture = None
        self._frontier_capture_count_this_episode = 0
        self._progress_capture_count_this_episode = 0
        self._precheckpoint_states.clear()
        self._rc_states.clear()
        self._rc_slot_pending = False
        self._rc_captured_flags_this_episode = set()
        self._rc_maps_seen_this_episode = set()
        self._reset_run_frontier()
        self._event_log.reset()
        if self._stepper is not None:
            self._stepper.new_episode()
        self._press(NOOP_BUTTON)
        self.steps = 0
        self.episode += 1
        self.render = True  # the screen image is always the observation
        # Compute fitness BEFORE building the observation so the goal-target
        # field in the RAM vector reflects any goal advance that fired on the
        # no-op startup step.
        self._calculate_fitness()
        return self.get_observation()

    def close(self):
        if self._is_closed:
            return
        self._is_closed = True

        if self._record_log_fh is not None:
            try:
                self._record_log_fh.close()
            except OSError:
                pass
            self._record_log_fh = None

        try:
            if hasattr(self, "pyboy"):
                self.pyboy.stop()
        except Exception as e:
            print(f"Error stopping PyBoy: {e}")

        try:
            if hasattr(self, "_tmpdir"):
                self._tmpdir.cleanup()
        except Exception as e:
            print(f"Error cleaning emu temp dir: {e}")

    def get_screen_image(self, no_resize=False):
        pil_image = self.pyboy.screen.image
        numpy_image = np.array(pil_image)[:, :, :3]

        use_grayscale = self.config["use_grayscale"]
        scaling_factor = self.config["scaling_factor"]

        if scaling_factor != 1.0 and not no_resize:
            new_width = int(numpy_image.shape[1] * scaling_factor)
            new_height = int(numpy_image.shape[0] * scaling_factor)
            pil_image = Image.fromarray(numpy_image)
            # BOX, hardcoded and NOT selectable; OBS_RESIZE_FILTER above is the
            # single source of truth and OBS_RESIZE_FILTER_NAME its recorded
            # name. At scaling_factor 0.5 one Game Boy tile is 4x4 scaled px,
            # and 160->80 / 144->72 are exact halvings, so BOX is an exact 2x2
            # area average with ZERO cross-tile leakage -- the tile isolation
            # TileGridCNN's patchify stem depends on. The LANCZOS this replaces
            # leaked 0.75 tile on all four sides at 5.490% of peak (measured),
            # so a tile's pixels reached into its neighbours' patch vectors.
            # This changes EVERY observation, so pre-change checkpoints, demos
            # and recordings are not comparable with anything after it.
            numpy_image = np.array(
                pil_image.resize((new_width, new_height), OBS_RESIZE_FILTER)
            )

        if use_grayscale:
            numpy_image = np.array(Image.fromarray(numpy_image).convert("L"))
            numpy_image = np.expand_dims(numpy_image, axis=-1)

        if use_grayscale:
            numpy_image = numpy_image.transpose(2, 0, 1)
        else:
            numpy_image = numpy_image.transpose(2, 0, 1)

        return numpy_image.astype(np.uint8)

    def get_location_data(self):
        variables = self.ram.get_variables()
        return {
            "x": variables["X"],
            "y": variables["Y"],
            "map_num": variables["map_num"],
            "room": variables["room"],
        }

    def save_step_img_data(self, fldr, outdir="./Training Outputs/Runs"):
        # Tag each saved PNG with the full game-engine location so the user
        # can manually verify goal-match conditions from the filename alone
        # without re-running the env. Also tag the save-state identifier so
        # multi-start runs can be split by starting state during review.
        variables = self.ram.get_variables()
        # Skip recording on transitional / junk RAM snapshots. Writing those
        # frames pollutes the recorded run with filenames like
        # "battlestate_unknown_122 x_0 y_0 map_0" that don't reflect a real
        # game state and make the recording harder to review.
        if not is_ram_state_valid(variables):
            return
        location = {
            "x": int(variables["X"]),
            "y": int(variables["Y"]),
            "map": int(variables["map_num"]),
            "bank": int(variables["map_bank"]),
            "room": int(variables["room"]),
            "battlestate": _battle_state_label(variables["battle_type"]),
            "playerstate": _player_state_label(variables["player_state"]),
            # Included so recorded runs can be parsed offline into a
            # per-tile walkability/warp map (consecutive step filenames
            # already give position + button + resulting position; warp
            # is the one signal that wasn't otherwise recoverable from the
            # filename alone). Purely diagnostic — affects only recorded
            # PNG filenames, never reward/observation/training behaviour.
            "warp": int(variables["warp_number"]),
        }
        episode_id = self.episode if self.use_episode_number else -1
        if self.record_format == "log":
            if self._record_log_fh is None:
                self._record_log_fh = open_trajectory_log(episode_id, fldr, outdir)
            write_trajectory_row(
                self._record_log_fh, self.steps, self.button, self._fitness, location
            )
        else:
            record_step(
                episode_id,
                self.steps,
                self.pyboy.screen.image,
                self.button,
                self._fitness,
                fldr,
                outdir,
                location=location,
            )

    def _debug_init_tracking(self):
        """Lazy-init the per-run debug accumulators. Called by
        save_debug_step_img_data before the first write. Safe to call
        repeatedly — only the first call has effect."""
        if getattr(self, "_debug_prev_windows", "__sentinel__") != "__sentinel__":
            return
        self._debug_prev_windows = None
        # change_counts: {window_name: {offset_int: count_int}}
        self._debug_change_counts = {}
        # values_seen: {window_name: {offset_int: set(int)}}
        self._debug_values_seen = {}
        # first_change_step: {window_name: {offset_int: int}}
        self._debug_first_change = {}
        self._debug_frames_written = 0

    def save_debug_step_img_data(self, fldr, outdir="./Training Outputs/Runs"):
        """Debug variant of save_step_img_data.

        Differences vs. save_step_img_data:
        - Records every frame, including ones where is_ram_state_valid()
          would reject (the *point* of the debug evaluator is to see those
          transitional states).
        - Appends a curated, high-signal subset of the extended RAM probes
          to the PNG filename so menu / battle / story state is visible at
          a glance.
        - Writes a sidecar `<png-filename>.json` next to the PNG containing
          the full extended-RAM dict plus byte windows. Use this for
          bit-level diffing across the scripted action sequence.
        - Tracks which byte-window offsets change frame-to-frame and
          accumulates per-address change counts so the user can scan a
          long rollout via the run_summary.json written by
          finalize_debug_run() rather than 2000 sidecar diffs by hand.
        """
        self._debug_init_tracking()
        variables = self.ram.get_variables()
        extended = self.ram.get_extended_variables()
        byte_windows = self.ram.get_debug_byte_windows()
        party_size, party_level, party_hp, party_exp = variables["party_info"]

        # PNG filename stays compact — matches save_step_img_data so paths
        # don't blow past the 255-byte limit on macOS / ext4. All extended
        # values land in the JSON sidecar instead.
        location = {
            "x": int(variables["X"]),
            "y": int(variables["Y"]),
            "map": int(variables["map_num"]),
            "bank": int(variables["map_bank"]),
            "room": int(variables["room"]),
            "battlestate": _battle_state_label(variables["battle_type"]),
            "playerstate": _player_state_label(variables["player_state"]),
        }

        record_step(
            self.episode if self.use_episode_number else -1,
            self.steps,
            self.pyboy.screen.image,
            self.button,
            self._fitness,
            fldr,
            outdir,
            location=location,
        )

        # Sidecar JSON with everything. record_step builds its own save_dir
        # (out_dir/phase[/episode_id]) — mirror that here so the .json
        # lands next to the .png.
        save_dir = os.path.join(outdir or "Results", fldr)
        if self.use_episode_number and self.episode != -1:
            save_dir = os.path.join(save_dir, str(self.episode))

        sidecar = {
            "step": int(self.steps),
            "episode": int(self.episode if self.use_episode_number else -1),
            "button": self.button,
            "reward": float(self._fitness),
            "ram_state_valid": bool(is_ram_state_valid(variables)),
            # Mirror the base ram getter (story_flags is omitted — it's a
            # 256-byte ndarray that bloats the JSON; the curated derived
            # flags are already in extended via the event-flag layer).
            "base": {
                "X": int(variables["X"]),
                "Y": int(variables["Y"]),
                "map_num": int(variables["map_num"]),
                "map_bank": int(variables["map_bank"]),
                "warp_number": int(variables["warp_number"]),
                "room": int(variables["room"]),
                "money": int(variables["money"]),
                "pokedex_seen": int(variables["pokedex_seen"]),
                "pokedex_owned": int(variables["pokedex_owned"]),
                "collision_down": int(variables["collision_down"]),
                "collision_up": int(variables["collision_up"]),
                "collision_left": int(variables["collision_left"]),
                "collision_right": int(variables["collision_right"]),
                "battle_type": int(variables["battle_type"]),
                "johto_badges": int(variables["johto_badges"]),
                "player_state": int(variables["player_state"]),
                "key_items_count": int(variables["key_items_count"]),
                "game_hour": int(variables["game_hour"]),
                "bgm_id": int(variables["bgm_id"]),
                "enemy_hp": int(variables["enemy_hp"]),
                "enemy_max_hp": int(variables["enemy_max_hp"]),
                "party_size": int(party_size),
                "party_total_level": int(party_level),
                "party_total_hp": int(party_hp),
                "party_total_exp": int(party_exp),
            },
            "extended": {k: int(v) for k, v in extended.items()},
            "byte_windows_hex": {
                name: " ".join(f"{b:02x}" for b in bs)
                for name, bs in byte_windows.items()
            },
        }

        # Compute per-frame change deltas vs. the previous frame's
        # byte windows. The first frame seeds the baseline — every later
        # frame compares against the frame immediately before it. This is
        # what makes a 2000-step rollout actionable: 99% of frames will
        # have an empty `byte_windows_changed`, and the user can grep
        # sidecars for the non-empty ones to find script firings.
        changed = {}
        if self._debug_prev_windows is not None:
            for name, bs in byte_windows.items():
                prev = self._debug_prev_windows.get(name)
                if prev is None or len(prev) != len(bs):
                    continue
                window_start = self.ram.debug_byte_windows[name][0]
                deltas = []
                for offset, (a, b) in enumerate(zip(prev, bs)):
                    if a == b:
                        continue
                    deltas.append(
                        {
                            "offset": offset,
                            "addr": f"0x{window_start + offset:04X}",
                            "from": int(a),
                            "to": int(b),
                        }
                    )
                    # Update accumulators
                    cc = self._debug_change_counts.setdefault(name, {})
                    cc[offset] = cc.get(offset, 0) + 1
                    vs = self._debug_values_seen.setdefault(name, {})
                    vs.setdefault(offset, set()).add(int(a))
                    vs[offset].add(int(b))
                    fc = self._debug_first_change.setdefault(name, {})
                    if offset not in fc:
                        fc[offset] = int(self.steps)
                if deltas:
                    changed[name] = deltas
        sidecar["byte_windows_changed"] = changed
        self._debug_prev_windows = byte_windows
        self._debug_frames_written += 1

        # Reuse the same filename stem record_step constructed.
        loc_chunk = ""
        for key in ("x", "y", "map", "bank", "room"):
            if key in location:
                loc_chunk += f"_{key}_{int(location[key])}"
        for key, val in location.items():
            if key not in ("x", "y", "map", "bank", "room"):
                loc_chunk += f"_{key}_{val}"
        json_name = (
            f"step_{self.steps}{loc_chunk}_btn_{self.button}"
            f"_reward_{round(float(self._fitness), 4)}.json"
        )
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, json_name), "w") as f:
            json.dump(sidecar, f, indent=2)

    def finalize_debug_run(self, fldr, outdir="./Training Outputs/Runs"):
        """Emit run_summary.json aggregating which byte-window offsets
        changed during this debug run. Call once at the end of a debug
        rollout. Cheap to call even if no debug frames were written —
        in that case the summary is empty.

        The summary's `addresses` array is sorted by `changes` descending
        so the user immediately sees the most-active offsets. Each entry
        has the absolute address (hex), the window it lives in, the
        change count, the step it first changed at, and every distinct
        value the byte took during the run. Use it as the entry point
        for investigating a long rollout — drill into specific frames
        only after identifying interesting addresses here.
        """
        # Lazy-init guards against finalize-before-any-frame.
        self._debug_init_tracking()

        save_dir = os.path.join(outdir or "Results", fldr)
        if self.use_episode_number and self.episode != -1:
            save_dir = os.path.join(save_dir, str(self.episode))
        os.makedirs(save_dir, exist_ok=True)

        # Flatten into one sorted address table for the headline view.
        addresses = []
        for name, offsets in self._debug_change_counts.items():
            window_start = self.ram.debug_byte_windows[name][0]
            for offset, count in offsets.items():
                values = sorted(self._debug_values_seen[name][offset])
                addresses.append(
                    {
                        "addr": f"0x{window_start + offset:04X}",
                        "window": name,
                        "offset": offset,
                        "changes": int(count),
                        "first_change_step": int(
                            self._debug_first_change[name][offset]
                        ),
                        "values_seen": values,
                        "n_distinct_values": len(values),
                    }
                )
        addresses.sort(key=lambda e: (-e["changes"], e["addr"]))

        summary = {
            "frames_written": int(self._debug_frames_written),
            "n_changed_addresses": len(addresses),
            "byte_window_ranges": {
                name: [f"0x{r[0]:04X}", f"0x{r[1]:04X}"]
                for name, r in self.ram.debug_byte_windows.items()
            },
            # Headline table: every address that flipped at least once.
            "addresses": addresses,
        }
        out_path = os.path.join(save_dir, "run_summary.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        return out_path

    def save_state(self, save_path, save_name):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path + "/" + save_name, "wb") as stateFile:
            self.pyboy.save_state(stateFile)

    def save_gym_state(self, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        emulator_state_buffer = io.BytesIO()
        self.pyboy.save_state(emulator_state_buffer)
        emulator_state_bytes = emulator_state_buffer.getvalue()

        gym_state = {
            "steps": self.steps,
            "episode": self.episode,
            "button": self.button,
            "_fitness": self._fitness,
            "done": self.done,
            "render": self.render,
            "reward_calculator": self.reward_calculator,
        }

        with open(save_path, "wb") as f:
            pickle.dump(
                {"emulator_state": emulator_state_bytes, "gym_state": gym_state}, f
            )

    def load_gym_state(self, load_path, updated_steps=None, updated_n_goals=None):
        try:
            with open(load_path, "rb") as f:
                combined_state = pickle.load(f)
        except FileNotFoundError:
            print("Could not find file at path:", load_path)
            print("Returning to initial state.")
            return self.reset()

        emulator_state_bytes = combined_state["emulator_state"]
        state_bytes_io = io.BytesIO(emulator_state_bytes)
        self.pyboy.load_state(state_bytes_io)
        self.state_bytes_content = emulator_state_bytes

        gym_state = combined_state["gym_state"]
        self.steps = gym_state["steps"]
        self.episode = gym_state["episode"]
        self.button = gym_state["button"]
        self._fitness = gym_state["_fitness"]
        self.done = gym_state["done"]
        self.render = gym_state["render"]
        self.reward_calculator = gym_state["reward_calculator"]

        if updated_steps:
            # New design has no goal-count target; just refresh the step
            # budget if the caller wanted a different one. ``updated_n_goals``
            # is accepted for callsite compatibility but ignored.
            self.reward_calculator.max_steps = int(updated_steps)
            self.done = False

        return self.get_observation()
