# -*- coding: utf-8 -*-
"""Unit tests for the v7 goal-stop monitor (plan slice S1).

Emulator-free: the monitor is pure stdlib window logic, and the agent
wiring is exercised on a SimpleNamespace stub bound to the real
VecPPOAgent._check_goal_stopping (stub pattern per
tests/test_reward_economy_rebuild.py).
"""

import inspect
import math
import types
import unittest

from PoliwhiRL.agents.PPO.goal_stop_monitor import GoalStopMonitor
from PoliwhiRL.agents.PPO.vec_ppo_agent import VecPPOAgent


def _mon(**over):
    """Enabled monitor with the D1 win criterion; reach_window shrunk to 10
    so tests can fill the reach deque without 100 records."""
    kw = dict(
        enabled=True,
        win_flags=(1213,),
        enter_rungs=(524289,),
        window=10,
        min_wins=8,
        min_total=20,
        reach_window=10,
        reach_min=5,
    )
    kw.update(over)
    return GoalStopMonitor(**kw)


class TestGoalStopMonitor(unittest.TestCase):
    def test_no_stop_below_min_total(self):
        m = _mon(min_total=20)
        for _ in range(10):  # 10 entered wins: window + reach satisfied
            m.record(True, True, True)
        self.assertFalse(m.should_stop())
        self.assertFalse(m.stopped)
        self.assertEqual(m.total_entered, 10)

    def test_eight_of_ten_with_full_reach_stops(self):
        m = _mon(min_total=10)
        for won in [True] * 8 + [False] * 2:
            m.record(True, won, True)
        self.assertTrue(m.should_stop())
        self.assertTrue(m.stopped)
        counts = m.reason_counts()
        self.assertEqual(counts["total_entered"], 10)
        self.assertEqual(counts["recent_wins"], 8)
        self.assertEqual(counts["reach_entries"], 10)

    def test_seven_of_ten_does_not_stop(self):
        m = _mon(min_total=10)
        for won in [True] * 7 + [False] * 3:
            m.record(True, won, True)
        self.assertFalse(m.should_stop())
        self.assertFalse(m.stopped)
        self.assertEqual(m.snapshot()["goal_stop_recent_wins"], 7.0)

    def test_seeded_episodes_excluded_from_all_counters(self):
        m = _mon(min_total=1, min_wins=1, window=1, reach_window=1, reach_min=1)
        for _ in range(50):  # seeded entered wins must count for nothing
            m.record(True, True, False)
        self.assertFalse(m.should_stop())
        snap = m.snapshot()
        self.assertEqual(snap["goal_stop_total_entries"], 0.0)
        self.assertEqual(snap["goal_stop_total_wins"], 0.0)
        self.assertEqual(snap["goal_stop_recent_wins"], 0.0)
        # A single honest NON-entered episode fills the reach deque but the
        # reach floor (entries >= 1) still blocks.
        m.record(False, False, True)
        self.assertFalse(m.should_stop())
        self.assertEqual(m.total_entered, 0)

    def test_reach_floor_blocks_otherwise_qualifying_stop(self):
        m = _mon(min_total=1, min_wins=2, window=2, reach_window=10, reach_min=5)
        m.record(True, True, True)
        m.record(True, True, True)  # (a)+(b) satisfied; reach deque not full
        self.assertFalse(m.should_stop())
        for _ in range(8):  # full deque, only 2 entries < reach_min 5
            m.record(False, False, True)
        self.assertFalse(m.should_stop())
        self.assertFalse(m.stopped)

    def test_latch_is_idempotent(self):
        m = _mon(min_total=10)
        for won in [True] * 8 + [False] * 2:
            m.record(True, won, True)
        self.assertTrue(m.should_stop())
        counts = m.reason_counts()
        for _ in range(30):  # a losing tail cannot un-stop a latched monitor
            m.record(True, False, True)
        self.assertTrue(m.should_stop())
        self.assertTrue(m.stopped)
        self.assertEqual(m.reason_counts(), counts)

    def test_window_slides_at_eleventh_entered_episode(self):
        m = _mon(min_total=1000)  # latch can never trip; watch the window
        for _ in range(10):
            m.record(True, True, True)
        self.assertEqual(m.snapshot()["goal_stop_recent_wins"], 10.0)
        m.record(True, False, True)  # 11th entered: oldest win falls out
        self.assertEqual(m.snapshot()["goal_stop_recent_wins"], 9.0)
        m.record(True, False, True)
        m.record(True, False, True)
        snap = m.snapshot()
        self.assertEqual(snap["goal_stop_recent_wins"], 7.0)
        self.assertEqual(snap["goal_stop_total_entries"], 13.0)
        self.assertFalse(m.should_stop())

    def test_all_entered_all_lost_never_stops(self):
        m = _mon(min_total=1, min_wins=1, window=5, reach_window=5, reach_min=1)
        for _ in range(50):
            m.record(True, False, True)
            self.assertFalse(m.should_stop())
        snap = m.snapshot()
        self.assertEqual(snap["goal_stop_total_entries"], 50.0)
        self.assertEqual(snap["goal_stop_total_wins"], 0.0)
        self.assertEqual(snap["goal_stop_recent_wins"], 0.0)

    def test_disabled_monitor_is_nan_and_record_noop(self):
        m = GoalStopMonitor(enabled=False, win_flags=(1213,), enter_rungs=(524289,))
        for _ in range(5):
            m.record(True, True, True)
        self.assertFalse(m.should_stop())
        self.assertFalse(m.stopped)
        self.assertEqual(m.total_entered, 0)
        snap = m.snapshot()
        self.assertEqual(
            sorted(snap),
            ["goal_stop_recent_wins", "goal_stop_total_entries", "goal_stop_total_wins"],
        )
        for v in snap.values():
            self.assertTrue(math.isnan(v))


class TestMonitorStatePersistence(unittest.TestCase):
    def test_get_set_state_round_trip(self):
        m = _mon(min_total=1000)  # latch cannot trip; watch counters/windows
        for entered, won in [(True, True), (False, False), (True, False), (True, True)]:
            m.record(entered, won, True)
        for _ in range(3):  # seeded records must be ignored everywhere
            m.record(True, True, False)
        fresh = _mon(min_total=1000)
        fresh.set_state(m.get_state())
        self.assertEqual(fresh.snapshot(), m.snapshot())
        self.assertEqual(fresh.should_stop(), m.should_stop())
        self.assertEqual(fresh.stopped, m.stopped)
        self.assertEqual(fresh.total_entered, m.total_entered)
        self.assertEqual(fresh.total_won, m.total_won)
        self.assertEqual(list(fresh._win_window), list(m._win_window))
        self.assertEqual(list(fresh._reach_window), list(m._reach_window))
        self.assertEqual(fresh._win_window.maxlen, m.window)
        self.assertEqual(fresh._reach_window.maxlen, m.reach_window)

    def test_set_state_is_defensive(self):
        m = _mon()
        m.record(True, True, True)
        before = m.get_state()
        for bad in (None, {}, {"total_entered": None, "win_window": None, "stopped": None}):
            m.set_state(bad)  # missing/None entries ignored wholesale
            self.assertEqual(m.get_state(), before)
        m.set_state({"total_won": "3", "stopped": 1})  # types coerced
        self.assertEqual(m.total_won, 3)
        self.assertIs(m.stopped, True)
        self.assertEqual(m._win_window.maxlen, m.window)  # maxlen preserved
        self.assertEqual(m._reach_window.maxlen, m.reach_window)

    def test_restore_carries_latch(self):
        m = _mon(min_total=10)
        for won in [True] * 8 + [False] * 2:
            m.record(True, won, True)
        self.assertTrue(m.should_stop())  # latch
        fresh = _mon(min_total=10)
        fresh.set_state(m.get_state())
        self.assertTrue(fresh.stopped)
        self.assertTrue(fresh.should_stop())  # immediately, no new records


def _stub_agent(enabled, **mon_over):
    """SimpleNamespace bound to the real _check_goal_stopping, mirroring the
    agent-stub pattern in tests/test_reward_economy_rebuild.py."""
    a = types.SimpleNamespace()
    a.config = {"goal_stop_enabled": enabled}
    a.total_rollouts = 7
    kw = dict(window=1, min_wins=1, min_total=1, reach_window=1, reach_min=1)
    kw.update(mon_over)
    a._goal_stop_monitor = GoalStopMonitor(
        enabled=enabled, win_flags=(1213,), enter_rungs=(524289,), **kw
    )
    a._check_goal_stopping = types.MethodType(VecPPOAgent._check_goal_stopping, a)
    return a


def _stop_reason(obj):
    """The exact save_model info-dict expression (guard included)."""
    return (
        "goal_stop"
        if getattr(getattr(obj, "_goal_stop_monitor", None), "stopped", False)
        else "completed"
    )


class TestAgentWiring(unittest.TestCase):
    def test_check_goal_stopping_wiring_and_stop_reason(self):
        # Config gate: disabled config -> False regardless of monitor state.
        off = _stub_agent(False)
        off._goal_stop_monitor.record(True, True, True)
        self.assertFalse(off._check_goal_stopping())

        a = _stub_agent(True)
        self.assertFalse(a._check_goal_stopping())  # nothing recorded yet
        a._goal_stop_monitor.record(True, True, True)
        self.assertTrue(a._check_goal_stopping())
        self.assertTrue(a._goal_stop_monitor.stopped)
        self.assertTrue(a._check_goal_stopping())  # latch: idempotent True
        self.assertEqual(_stop_reason(a), "goal_stop")
        # The save_model guard defaults to "completed" without a monitor.
        self.assertEqual(_stop_reason(types.SimpleNamespace()), "completed")
        # Source-level drift guards: the real save_model must keep emitting
        # stop_reason and persisting monitor state, and the restore path must
        # keep reading the goal_stop entry back.
        self.assertIn("stop_reason", inspect.getsource(VecPPOAgent.save_model))
        self.assertIn("get_state", inspect.getsource(VecPPOAgent.save_model))
        self.assertIn("goal_stop", inspect.getsource(VecPPOAgent._restore_curriculum_state))


if __name__ == "__main__":
    unittest.main()


class TestBestGoalScore(unittest.TestCase):
    """v8 plan I4: honest wins per reach window, and the best-goal latch."""

    def _mon(self, **kw):
        cfg = dict(enabled=True, win_flags=[1213], enter_rungs=[524289], reach_window=5)
        cfg.update(kw)
        return GoalStopMonitor(**cfg)

    def test_score_counts_honest_wins_in_reach_window(self):
        m = self._mon()
        for entered, won, honest in [
            (True, True, True),
            (True, True, False),  # seeded: ignored
            (True, False, True),
            (False, False, True),
            (True, True, True),
        ]:
            m.record(entered, won, honest)
        self.assertEqual(m.goal_score(), 2)

    def test_best_goal_needs_full_window_and_strict_improvement(self):
        m = self._mon()
        for _ in range(4):
            m.record(True, True, True)
        self.assertFalse(m.take_best_goal())  # window not full
        m.record(True, True, True)
        self.assertTrue(m.take_best_goal())  # 5/5
        self.assertFalse(m.take_best_goal())  # equal: no rewrite
        m.record(False, False, True)
        self.assertFalse(m.take_best_goal())  # 4/5 < best
        self.assertEqual(m.best_goal_score, 5)

    def test_state_round_trip_keeps_best_and_window(self):
        m = self._mon()
        for won in (True, False, True, True, True):
            m.record(True, won, True)
        m.take_best_goal()
        m2 = self._mon()
        m2.set_state(m.get_state())
        self.assertEqual(m2.goal_score(), 4)
        self.assertEqual(m2.best_goal_score, 4)
        self.assertFalse(m2.take_best_goal())

    def test_disabled_scores_nan_and_never_takes_best(self):
        m = self._mon(enabled=False)
        m.record(True, True, True)
        self.assertNotEqual(m.goal_score(), m.goal_score())
        self.assertFalse(m.take_best_goal())
