# -*- coding: utf-8 -*-
"""The observation vector's layout: the one contract shared by the env (which
writes it), the model (which splits it) and the tests.

The "RAM vector" is a flat float32 array with five consecutive sections:

  scalars | categorical ids | event flags | event memory | screen grid

* scalars       -- [0, 1]-ish features fed straight to the RAM encoder.
* categorical   -- integer ids (stored as floats) the model looks up in
                   embedding tables: the current map and the music track. Both
                   are categories; feeding them as id/255 magnitudes (the old
                   encoding) made neighbouring ids look alike.
* event flags   -- the curated story-flag bits (checkpoints.DERIVED_FLAG_TABLE):
                   the game's own long-term memory of what has happened.
* event memory  -- EVENT_SLOTS slots, newest first, each EVENT_FIELDS wide,
                   written by gym_env's EventLog when something happens (map
                   entered, flag set, battle ended, ...). They are raw
                   descriptors, not network activations, so the model re-encodes
                   them at update time and the gradient reaches a memory of any
                   age -- the Transformer-XL cache it sits beside is detached
                   and only spans mem_len steps.
* screen grid   -- one cell per player step over the visible screen: a terrain
                   class id per cell (GRID_CLASSES), then a visited-this-episode
                   bit per cell. The image encoder adds both onto its tile grid.

Everything here is plain Python so the model can import it without pulling in
the emulator.
"""
from PoliwhiRL.checkpoints import DERIVED_FLAG_TABLE
from PoliwhiRL.environment.RAM import BATTLE_MOVE_FIELDS, BATTLE_TYPE_IDS, PARTY_SLOT_FIELDS

# --- scalars ---------------------------------------------------------------

# Outcome of the previous action, from comparing consecutive steps (see
# gym_env.EventLog.outcome). It is an input, and the model's auxiliary head
# learns to predict the NEXT one from (state, action): moving, bumping a wall,
# going through a door and starting a battle are exactly the affordances the
# policy has to recognise.
OUTCOME_CLASSES = (
    "other",  # text advance, menu, wait
    "moved",  # same map, new tile
    "bumped",  # walked into something: same tile, already facing it
    "turned",  # faced a new direction without moving
    "map_changed",  # door, stairs, map edge, whiteout
    "battle_started",
    "script_started",  # a text box or script took over
)
N_OUTCOMES = len(OUTCOME_CLASSES)

_MENU_KEYS = (
    "menu_cursor_visible",
    "menu_cursor_row",
    "menu_cursor_col",
    "yes_no_open",
    "naming_open",
)
_BATTLE_ID_KEYS = (
    tuple(f"enemy_type_{t}" for t in BATTLE_TYPE_IDS)
    + tuple(f"own_type_{t}" for t in BATTLE_TYPE_IDS)
    + ("enemy_level", "battle_mon_hp_frac")
)
# Battle decision block (RAM.get_battle_block, v8): the active mon's moves
# with type effectiveness against the enemy, and per-slot party state for
# switching. Appended after the v7 scalars.
BATTLE_BLOCK_KEYS = (
    tuple(f"move{j}_{f}" for j in range(4) for f in BATTLE_MOVE_FIELDS)
    + tuple(f"slot{i}_{f}" for i in range(6) for f in PARTY_SLOT_FIELDS)
    + ("battle_mon_level", "heal_items")
)
N_BATTLE_BLOCK = len(BATTLE_BLOCK_KEYS)
SCALAR_KEYS = (
    ("facing_up", "facing_down", "facing_left", "facing_right")
    + ("party_size", "party_level", "money", "pokedex_seen", "pokedex_owned")
    + ("battle_none", "battle_wild", "battle_trainer")
    + ("johto_badges_count", "key_items_count", "pokeball_count")
    # wPlayerState: 0 walk, 1 bike, 4 surf (pokecrystal PLAYER_*; skate unused).
    + ("player_walk", "player_bike", "player_surf")
    # Crystal's three times of day (encounters and some events depend on it).
    + ("time_morning", "time_day", "time_night")
    # Battle-only: zero outside battle so a stale value never aliases states.
    + ("enemy_hp_ratio", "player_pp1", "player_pp2", "player_pp3", "player_pp4")
    + _BATTLE_ID_KEYS
    + ("script_active", "text_box_open")
    + _MENU_KEYS
    + ("party_hp_frac", "party_pp_frac", "lead_hp_frac", "lead_attack_pp_frac", "able_party_frac")
    + ("stagnation_clock", "last_step_frames")
    # Way-out sense: path direction and distance to the nearest way into a map
    # not yet entered this episode (gym_env._exit_sense).
    + ("exit_dir_x", "exit_dir_y", "exit_distance")
    + tuple(f"last_outcome_{name}" for name in OUTCOME_CLASSES)
    + BATTLE_BLOCK_KEYS
)
N_SCALARS = len(SCALAR_KEYS)

# --- categorical ids -------------------------------------------------------

# map id = bank * 96 + num; 0 is "unknown / hidden" (bank 0 is not a real map
# group). Crystal has 26 groups of at most 91 maps (388 in all,
# tools/rom_maps/map_constants.asm); anything out of range reads as unknown.
_MAPS_PER_BANK = 96
_MAX_BANK = 26
MAP_VOCAB = (_MAX_BANK + 1) * _MAPS_PER_BANK
BGM_VOCAB = 256
CATEGORICAL_KEYS = ("map_id", "bgm_id")


def map_id(bank, num):
    bank, num = int(bank), int(num)
    if not (0 < bank <= _MAX_BANK and 0 <= num < _MAPS_PER_BANK):
        return 0
    return bank * _MAPS_PER_BANK + num


# --- event flags -----------------------------------------------------------

FLAG_KEYS = tuple(name for _, name in DERIVED_FLAG_TABLE)
N_FLAGS = len(FLAG_KEYS)

# --- event memory ----------------------------------------------------------

EVENT_TYPES = (
    "empty",
    "map_entered",
    "flag_set",
    "battle_won",
    "battle_ended",  # fled, caught, or lost
    "mon_gained",  # party size or pokedex-owned went up
    "key_item_gained",
    "whiteout",
    "healed",
)
N_EVENT_TYPES = len(EVENT_TYPES)
EVENT_SLOTS = 64
# type id, map id, x, y, age, detail id (flag index + 1 for flag_set, else 0)
EVENT_FIELDS = ("type", "map", "x", "y", "age", "detail")
N_EVENT_FIELDS = len(EVENT_FIELDS)
EVENT_DETAIL_VOCAB = N_FLAGS + 1
EVENT_XY_SCALE = 128.0  # biggest early maps are 90 steps long
EVENT_AGE_SCALE = 65536.0  # log1p(age) / log1p(scale)

# --- screen grid -----------------------------------------------------------

GRID_ROWS, GRID_COLS = 9, 10  # 144x160 px / 16: one cell per player step
GRID_PLAYER_ROW, GRID_PLAYER_COL = 4, 4
GRID_CELLS = GRID_ROWS * GRID_COLS
GRID_CLASSES = (
    "unknown",  # off the decodable map, or during a script
    "floor",
    "grass",  # wild encounters
    "blocked",
    "water",
    "cut_tree",
    "warp",  # door, stairs, cave mouth
    "ledge_right",
    "ledge_left",
    "ledge_up",
    "ledge_down",
    "npc",
)
N_GRID_CLASSES = len(GRID_CLASSES)

# --- the whole vector ------------------------------------------------------


def _section(start, length):
    return slice(start, start + length)


SCALARS = _section(0, N_SCALARS)
CATEGORICAL = _section(SCALARS.stop, len(CATEGORICAL_KEYS))
FLAGS = _section(CATEGORICAL.stop, N_FLAGS)
EVENTS = _section(FLAGS.stop, EVENT_SLOTS * N_EVENT_FIELDS)
GRID_CLASS = _section(EVENTS.stop, GRID_CELLS)
GRID_VISITED = _section(GRID_CLASS.stop, GRID_CELLS)
OBS_DIM = GRID_VISITED.stop

FEATURE_KEYS = (
    SCALAR_KEYS
    + CATEGORICAL_KEYS
    + FLAG_KEYS
    + tuple(f"event_{s}_{f}" for s in range(EVENT_SLOTS) for f in EVENT_FIELDS)
    + tuple(f"grid_class_{r}_{c}" for r in range(GRID_ROWS) for c in range(GRID_COLS))
    + tuple(f"grid_visited_{r}_{c}" for r in range(GRID_ROWS) for c in range(GRID_COLS))
)
assert len(FEATURE_KEYS) == OBS_DIM
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_KEYS)}
assert len(FEATURE_INDEX) == OBS_DIM, "duplicate observation key"
