# -*- coding: utf-8 -*-
"""Reverse-curriculum state rings (v8 plan, I1).

``gym_env`` keeps recent clean save-states in a ring. When a targeted rung
fires, the ring is persisted newest-first as rank 1, 2, ... and the agent
seeds practice episodes from rank 1 outward, promoting to deeper ranks as
seeded success rises.

``LinearRing`` is the pre-v8 behaviour: one state per interval, the last
``maxlen`` kept, so the ranks sit at a fixed spacing.

``LogSpacedRing`` keeps states at roughly doubling ages: at most
``per_level`` states per age level, where level 0 covers ages [0, 2*base)
and level j >= 1 covers [base * 2**j, base * 2**(j + 1)). Within a level the
youngest and oldest survive. With a state offered every ``base`` steps, rank
1 sits within about one base interval of the fire and consecutive ranks are
roughly a factor of 2 apart, out to ``horizon`` steps. That is the shape a
reverse curriculum wants: start next to the goal, then back off
geometrically. v7's linear ring at interval 512 left flag 1213's nearest
start 901 steps away (in Sprout Tower 3F, before the gym).

Both store dicts carrying at least ``"step"`` (the env step the state was
taken at), iterate oldest-first, and support ``reversed()``, ``len()``,
``append()`` and ``clear()`` like the deque they replace.
"""

import math
from collections import deque


class LinearRing:
    def __init__(self, maxlen):
        self._d = deque(maxlen=max(1, int(maxlen)))

    def append(self, item):
        self._d.append(item)

    def clear(self):
        self._d.clear()

    def __iter__(self):
        return iter(self._d)

    def __reversed__(self):
        return reversed(self._d)

    def __len__(self):
        return len(self._d)

    def __bool__(self):
        return bool(self._d)


class LogSpacedRing:
    def __init__(self, base, horizon, per_level=2):
        self.base = max(1, int(base))
        self.horizon = max(self.base, int(horizon))
        self.per_level = max(2, int(per_level))
        self._items = []  # oldest first

    def level(self, age):
        if age < 2 * self.base:
            return 0
        return int(math.floor(math.log2(age / self.base)))

    def append(self, item):
        now = int(item["step"])
        self._items.append(item)
        self._items = [it for it in self._items if now - int(it["step"]) <= self.horizon]
        by_level = {}
        for it in self._items:
            by_level.setdefault(self.level(now - int(it["step"])), []).append(it)
        keep = set()
        for members in by_level.values():
            if len(members) <= self.per_level:
                keep.update(id(m) for m in members)
                continue
            # members are oldest-first; keep the oldest and the youngest
            # (and, for per_level > 2, evenly spaced ones between them).
            n = self.per_level
            idx = {round(i * (len(members) - 1) / (n - 1)) for i in range(n)}
            keep.update(id(members[i]) for i in idx)
        self._items = [it for it in self._items if id(it) in keep]

    def clear(self):
        self._items = []

    def ages(self, now=None):
        """Ages (steps before ``now``, default the newest state) newest first."""
        if not self._items:
            return []
        now = int(self._items[-1]["step"]) if now is None else int(now)
        return [now - int(it["step"]) for it in reversed(self._items)]

    def __iter__(self):
        return iter(self._items)

    def __reversed__(self):
        return reversed(self._items)

    def __len__(self):
        return len(self._items)

    def __bool__(self):
        return bool(self._items)


def make_ring(config):
    """The ring the config asks for (``reverse_curriculum_ring``)."""
    mode = str(config.get("reverse_curriculum_ring", "linear")).lower()
    interval = max(1, int(config.get("reverse_curriculum_interval", 512)))
    if mode == "log":
        return LogSpacedRing(interval, int(config.get("reverse_curriculum_horizon", 8192)))
    if mode != "linear":
        raise ValueError(f"reverse_curriculum_ring must be 'linear' or 'log', got {mode!r}")
    return LinearRing(int(config.get("reverse_curriculum_buffer_size", 16)))
