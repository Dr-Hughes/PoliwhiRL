# -*- coding: utf-8 -*-
"""Per-episode event log: the observation's long-term memory section and the
previous action's outcome.

The policy's Transformer-XL cache spans only ``mem_len`` steps, and its
contents are detached activations, so the model cannot learn what to keep in
it beyond one training segment. This log is the other half of the memory: a
FIFO of the last ``EVENT_SLOTS`` things that happened this episode (a map
entered, a story flag set, a battle won or ended, a Pokémon or key item
gained, a whiteout, a heal), each stored as a handful of raw numbers. The
whole log rides in every observation, so at update time the model re-encodes
it with its current weights and the gradient reaches every slot, however old.

Events are coarse on purpose: a map visit lasts tens to hundreds of steps, so
64 slots reach back thousands of steps.
"""
from collections import deque
import math

from PoliwhiRL.checkpoints import DERIVED_FLAG_TABLE, OBSERVATION_ZEROED_FLAGS
from PoliwhiRL.environment import obs_layout as L

_EVENT = {name: i for i, name in enumerate(L.EVENT_TYPES)}
_OUTCOME = {name: i for i, name in enumerate(L.OUTCOME_CLASSES)}
_BUTTON_DIRECTION = {"up": 1, "down": 2, "left": 3, "right": 4}
_TEXT_BOX_UI_BYTE = 7  # 0xCF07 while a text box is drawn (RAM_MAPPING.md)
_AGE_NORM = math.log1p(L.EVENT_AGE_SCALE)


def observed_flags(story_flags):
    """The curated story-flag bits, in DERIVED_FLAG_TABLE order, with the
    observation-zeroed flags held at 0."""
    out = []
    for flag_num, _name in DERIVED_FLAG_TABLE:
        if flag_num in OBSERVATION_ZEROED_FLAGS:
            out.append(0)
        else:
            out.append((int(story_flags[flag_num // 8]) >> (flag_num % 8)) & 1)
    return tuple(out)


class EventLog:
    def __init__(self, slots=L.EVENT_SLOTS):
        self.slots = int(slots)
        self.reset()

    def reset(self):
        # (type, map_id, x, y, step, detail), newest last.
        self.events = deque(maxlen=self.slots)
        self.outcome = _OUTCOME["other"]
        self._prev = None
        self._enemy_hp_ratio = 1.0

    def _add(self, kind, snap, step, detail=0):
        self.events.append(
            (_EVENT[kind], snap["map"], snap["x"], snap["y"], int(step), int(detail))
        )

    @staticmethod
    def _snapshot(env_vars, counters):
        party_size = int(env_vars["party_info"][0])
        return {
            "map": L.map_id(env_vars["map_bank"], env_vars["map_num"]),
            "x": int(env_vars["X"]),
            "y": int(env_vars["Y"]),
            "facing": int(env_vars.get("player_direction", 0)),
            "battle": int(env_vars.get("battle_type", 0)),
            "script": bool(env_vars.get("script_active", False))
            or int(env_vars.get("ui_byte", 0)) == _TEXT_BOX_UI_BYTE,
            "flags": observed_flags(env_vars["story_flags"]),
            "mons": (party_size, int(env_vars.get("pokedex_owned", 0))),
            "key_items": int(env_vars.get("key_items_count", 0)),
            "whiteouts": int(counters.get("whiteouts", 0)),
            "heals": int(counters.get("heals", 0)),
        }

    def observe(self, env_vars, button, step, counters, valid=True):
        """Fold one step in. ``counters`` carries the reward module's
        whiteout / heal tallies; ``valid`` is False for a RAM read taken
        mid-transition (rewards.is_ram_state_valid), which is skipped so a
        garbage map id never becomes an event."""
        if not valid:
            self.outcome = _OUTCOME["other"]
            return self.outcome
        now = self._snapshot(env_vars, counters)
        prev = self._prev
        if now["battle"]:
            hp = int(env_vars.get("enemy_hp", 0))
            max_hp = max(1, int(env_vars.get("enemy_max_hp", 1)))
            self._enemy_hp_ratio = min(max(hp, 0) / max_hp, 1.0)
        if prev is None:
            self._add("map_entered", now, step)
            self.outcome = _OUTCOME["other"]
            self._prev = now
            return self.outcome

        if now["map"] != prev["map"]:
            self._add("map_entered", now, step)
        for i, (was, is_set) in enumerate(zip(prev["flags"], now["flags"])):
            if is_set and not was:
                self._add("flag_set", now, step, detail=i + 1)
        if prev["battle"] and not now["battle"]:
            self._add("battle_won" if self._enemy_hp_ratio <= 0.0 else "battle_ended", now, step)
            self._enemy_hp_ratio = 1.0
        if now["mons"][0] > prev["mons"][0] or now["mons"][1] > prev["mons"][1]:
            self._add("mon_gained", now, step)
        if now["key_items"] > prev["key_items"]:
            self._add("key_item_gained", now, step)
        if now["whiteouts"] > prev["whiteouts"]:
            self._add("whiteout", now, step)
        if now["heals"] > prev["heals"]:
            self._add("healed", now, step)

        pressed = _BUTTON_DIRECTION.get(button)
        same_tile = now["map"] == prev["map"] and (now["x"], now["y"]) == (prev["x"], prev["y"])
        free = not (now["battle"] or prev["battle"] or now["script"] or prev["script"])
        if now["battle"] and not prev["battle"]:
            outcome = "battle_started"
        elif now["map"] != prev["map"]:
            outcome = "map_changed"
        elif not now["battle"] and not same_tile:
            outcome = "moved"
        elif free and pressed and pressed == prev["facing"]:
            outcome = "bumped"
        elif free and pressed and now["facing"] != prev["facing"]:
            outcome = "turned"
        elif now["script"] and not prev["script"]:
            outcome = "script_started"
        else:
            outcome = "other"
        self.outcome = _OUTCOME[outcome]
        self._prev = now
        return self.outcome

    def encode(self, step):
        """Flat EVENT_SLOTS x EVENT_FIELDS list, newest first, zero-padded
        (type 0 = empty slot)."""
        out = []
        for kind, mid, x, y, at, detail in reversed(self.events):
            out.extend(
                (
                    float(kind),
                    float(mid),
                    min(x / L.EVENT_XY_SCALE, 1.0),
                    min(y / L.EVENT_XY_SCALE, 1.0),
                    min(math.log1p(max(int(step) - at, 0)) / _AGE_NORM, 1.0),
                    float(detail),
                )
            )
        out.extend([0.0] * (self.slots * L.N_EVENT_FIELDS - len(out)))
        return out
