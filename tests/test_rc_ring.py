# -*- coding: utf-8 -*-
"""Reverse-curriculum rings and slot deferral (v8 plan, I1)."""

import types
import unittest

from PoliwhiRL.environment.rc_ring import LinearRing, LogSpacedRing, make_ring
from PoliwhiRL.environment.visit_archive import VisitArchive
from tests.test_step_penalty import _env_vars


def _fill(ring, until, every=64, start=64):
    for t in range(start, until, every):
        ring.append({"step": t})


class TestLogSpacedRing(unittest.TestCase):
    def test_rank1_is_the_newest_state(self):
        r = LogSpacedRing(64, 8192)
        _fill(r, 20000)
        self.assertEqual(r.ages()[0], 0)
        self.assertEqual(list(reversed(r))[0]["step"], max(it["step"] for it in r))

    def test_consecutive_ranks_at_most_double_after_warmup(self):
        r = LogSpacedRing(64, 8192)
        for t in range(64, 40000, 64):
            r.append({"step": t})
            if t < 9000:
                continue
            ages = r.ages()
            for younger, older in zip(ages, ages[1:]):
                self.assertLessEqual(older, 2.0 * max(younger, 64) + 1e-9, (t, ages))

    def test_horizon_and_size_bound(self):
        r = LogSpacedRing(64, 8192)
        for t in range(64, 40000, 64):
            r.append({"step": t})
            self.assertLessEqual(max(r.ages()), 8192)
            self.assertLessEqual(len(r), 16)
        self.assertGreater(max(r.ages()), 4096)  # it does reach far back

    def test_at_most_per_level_states_per_level(self):
        r = LogSpacedRing(64, 8192)
        _fill(r, 30000)
        counts = {}
        for age in r.ages():
            counts[r.level(age)] = counts.get(r.level(age), 0) + 1
        self.assertTrue(all(c <= 2 for c in counts.values()), counts)

    def test_irregular_offers_keep_the_newest_and_stay_ordered(self):
        r = LogSpacedRing(64, 8192)
        steps = [64, 130, 200, 330, 333, 900, 1500, 1501, 4000, 9000, 9100]
        for t in steps:
            r.append({"step": t})
        got = [it["step"] for it in r]
        self.assertEqual(got, sorted(got))
        self.assertEqual(got[-1], 9100)
        self.assertTrue(all(9100 - s <= 8192 for s in got))

    def test_clear(self):
        r = LogSpacedRing(64, 8192)
        _fill(r, 1000)
        r.clear()
        self.assertEqual(len(r), 0)
        self.assertFalse(r)


class TestMakeRing(unittest.TestCase):
    def test_default_is_linear_with_buffer_size(self):
        r = make_ring({"reverse_curriculum_buffer_size": 3})
        self.assertIsInstance(r, LinearRing)
        _fill(r, 1000)
        self.assertEqual(len(r), 3)

    def test_log_mode(self):
        r = make_ring(
            {
                "reverse_curriculum_ring": "log",
                "reverse_curriculum_interval": 64,
                "reverse_curriculum_horizon": 4096,
            }
        )
        self.assertIsInstance(r, LogSpacedRing)
        self.assertEqual((r.base, r.horizon), (64, 4096))

    def test_unknown_mode_fails_loudly(self):
        with self.assertRaises(ValueError):
            make_ring({"reverse_curriculum_ring": "logg"})


class _FakePyBoy:
    def save_state(self, buf):
        buf.write(b"state")


def _env(ring_config, targets=(30,)):
    """A stand-in for PyBoyEnvironment carrying just what the RC ring
    buffering reads, with the real method bound to it."""
    from PoliwhiRL.environment.gym_env import PyBoyEnvironment

    e = types.SimpleNamespace()
    e._rc_enabled = True
    e._goexplore_snapshot_dir = "/unused"
    e._rc_interval = int(ring_config.get("reverse_curriculum_interval", 512))
    e._rc_states = make_ring(ring_config)
    e._rc_slot_pending = False
    e.visit_archive = VisitArchive()
    e.visit_archive.set_rc_targets(list(targets))
    e.pyboy = _FakePyBoy()
    e.steps = 0
    e._last_env_vars = _env_vars()
    e.buffer = types.MethodType(PyBoyEnvironment._maybe_buffer_rc_state, e)
    return e


def _run(e, n, busy=()):
    """Advance n steps; steps in `busy` are inside a battle."""
    for _ in range(n):
        e.steps += 1
        ev = _env_vars()
        ev["battle_type"] = 1 if e.steps in busy else 0
        e._last_env_vars = ev
        e.buffer()


class TestSlotDeferral(unittest.TestCase):
    def test_slot_due_in_battle_is_taken_at_next_clean_step(self):
        e = _env({"reverse_curriculum_interval": 64})
        _run(e, 200, busy=set(range(120, 140)))  # slot 128 lands in battle
        self.assertEqual([it["step"] for it in e._rc_states], [64, 140, 192])

    def test_no_targets_buffers_nothing(self):
        e = _env({"reverse_curriculum_interval": 64}, targets=())
        _run(e, 300)
        self.assertEqual(len(e._rc_states), 0)

    def test_log_ring_through_env_keeps_rank1_close_to_a_battle_heavy_fire(self):
        # A Falkner-like tail: a long battle right before the fire. With the
        # linear 512 ring and dropping, rank 1 could sit ~1000 steps out;
        # here it is the last clean step before the battle.
        e = _env(
            {
                "reverse_curriculum_ring": "log",
                "reverse_curriculum_interval": 64,
                "reverse_curriculum_horizon": 8192,
            }
        )
        battle = set(range(5010, 5401))  # the win fires inside the battle
        _run(e, 5400, busy=battle)
        fire_step = 5400
        newest = max(it["step"] for it in e._rc_states)
        self.assertLessEqual(fire_step - newest, 390 + 64)  # battle length + one interval
        self.assertLess(newest, 5010)
        dists = sorted(fire_step - it["step"] for it in e._rc_states)
        self.assertGreater(dists[-1], 4000)


if __name__ == "__main__":
    unittest.main()
