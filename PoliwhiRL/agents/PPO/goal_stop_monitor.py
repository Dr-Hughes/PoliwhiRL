# -*- coding: utf-8 -*-
"""Goal-stop monitor — let a run STOP ITSELF once the objective is solved.

Purpose: a stage run (e.g. pre_falkner_v7) should end when the policy has
learned the stage's trainer fight, instead of burning the remaining rollout
budget saturating an already-solved objective. This module is the pure
window logic; the agent hooks it per completed episode and breaks the
training loop when it latches (see VecPPOAgent._check_goal_stopping).

Criterion (plan D1) — stop at the first rollout where ALL hold:

  (a) total honest ENTERED episodes >= ``min_total``;
  (b) wins among the last ``window`` honest ENTERED episodes >= ``min_wins``;
  (c) reach floor: entries among the last ``reach_window`` honest episodes
      >= ``reach_min``, and that window must be FULL.

(b) is the requested sustained high win-rate; (a) guards lucky streaks on
tiny samples; (c) blocks the degenerate "win" of simply no longer entering
battles. ENTERED = the trainer-battle milestone rung fired this episode;
WON = the beat-the-leader flag fired this episode.

Honest episodes only: seeded episodes (Go-Explore / reverse-curriculum
snapshot starts) begin deep in already-solved territory, so their entries
and wins are inflated and say nothing about from-scratch competence —
project convention is to split honest vs seeded before judging anything.
Disabled monitors record nothing and report NaN ("NaN = unmeasured").
"""

from collections import deque


class GoalStopMonitor:
    """Sliding-window latch for the D1 goal-stop criterion. Pure stdlib."""

    def __init__(
        self,
        enabled=False,
        win_flags=(),
        enter_rungs=(),
        window=10,
        min_wins=8,
        min_total=20,
        reach_window=100,
        reach_min=5,
    ):
        self.enabled = bool(enabled)
        # Exposed so the agent's per-episode record site reads the SAME
        # identity sets instead of duplicating config reads.
        self.win_flags = frozenset(int(f) for f in win_flags or ())
        self.enter_rungs = frozenset(int(r) for r in enter_rungs or ())
        self.window = int(window)
        self.min_wins = int(min_wins)
        self.min_total = int(min_total)
        self.reach_window = int(reach_window)
        self.reach_min = int(reach_min)
        self.total_entered = 0
        self.total_won = 0
        self.stopped = False
        # won-bools, appended ONLY for ENTERED episodes (criterion b).
        self._win_window = deque(maxlen=self.window)
        # entered-bools, appended for EVERY honest episode (criterion c).
        self._reach_window = deque(maxlen=self.reach_window)
        # won-bools for EVERY honest episode, same length as the reach window:
        # goal_score() = honest wins per reach window, the best-goal
        # checkpoint's selection metric (v8 plan I4).
        self._honest_win_window = deque(maxlen=self.reach_window)
        self.best_goal_score = -1
        self._stop_counts = None

    def record(self, entered, won, honest):
        """Fold one completed episode in. No-op unless enabled AND honest."""
        if not self.enabled or not honest:
            return
        entered = bool(entered)
        self._reach_window.append(entered)
        self._honest_win_window.append(bool(won) and entered)
        if entered:
            self.total_entered += 1
            won = bool(won)
            self._win_window.append(won)
            if won:
                self.total_won += 1

    def should_stop(self):
        """True once the D1 criterion holds. Latches: the first True sets
        ``stopped`` and freezes ``reason_counts()``; later calls (and later
        losing episodes) cannot un-stop the run."""
        if not self.enabled:
            return False
        if self.stopped:
            return True
        recent_wins = int(sum(self._win_window))
        reached = int(sum(self._reach_window))
        if (
            self.total_entered >= self.min_total
            and recent_wins >= self.min_wins
            and len(self._reach_window) == self.reach_window
            and reached >= self.reach_min
        ):
            self.stopped = True
            self._stop_counts = {
                "total_entered": self.total_entered,
                "total_won": self.total_won,
                "recent_wins": recent_wins,
                "min_wins": self.min_wins,
                "entered_window": len(self._win_window),
                "min_total": self.min_total,
                "reach_entries": reached,
                "reach_window": len(self._reach_window),
                "reach_min": self.reach_min,
            }
        return self.stopped

    def goal_score(self):
        """Honest wins in the last ``reach_window`` honest episodes — how often
        a from-scratch episode completes the stage objective right now. NaN
        while disabled; meaningful once the window is full."""
        if not self.enabled:
            return float("nan")
        return int(sum(self._honest_win_window))

    def take_best_goal(self):
        """True (and records the new best) when the window is full and
        goal_score() strictly beats the best so far — the agent then writes
        Checkpoints/best_goal/. Strict, so a plateau does not rewrite the
        checkpoint every save, and the earliest policy at a score is kept."""
        if not self.enabled or len(self._honest_win_window) < self.reach_window:
            return False
        score = self.goal_score()
        if score > self.best_goal_score:
            self.best_goal_score = score
            return True
        return False

    def reason_counts(self):
        """The deciding counts at latch time, for the stop print."""
        return dict(self._stop_counts or {})

    def snapshot(self):
        """Per-episode series values. ALL THREE are NaN when the monitor is
        disabled ("NaN = unmeasured" convention), so the series keys stay
        present and parallel in every run's episode_data."""
        if not self.enabled:
            nan = float("nan")
            return {
                "goal_stop_total_entries": nan,
                "goal_stop_total_wins": nan,
                "goal_stop_recent_wins": nan,
            }
        return {
            "goal_stop_total_entries": float(self.total_entered),
            "goal_stop_total_wins": float(self.total_won),
            "goal_stop_recent_wins": float(sum(self._win_window)),
        }

    def get_state(self):
        """Plain-dict snapshot of counters, both windows and the latch, for
        checkpointing. Enabled-independent: works (and is restored) either way."""
        return {
            "total_entered": int(self.total_entered),
            "total_won": int(self.total_won),
            "win_window": [bool(v) for v in self._win_window],
            "reach_window": [bool(v) for v in self._reach_window],
            "honest_win_window": [bool(v) for v in self._honest_win_window],
            "best_goal_score": int(self.best_goal_score),
            "stopped": bool(self.stopped),
        }

    def set_state(self, state):
        """Restore a get_state() snapshot defensively: missing/None entries are
        ignored, values coerced, both deques rebuilt preserving maxlen, and the
        counters plus latch carried."""
        if not state:
            return
        if state.get("total_entered") is not None:
            self.total_entered = int(state["total_entered"])
        if state.get("total_won") is not None:
            self.total_won = int(state["total_won"])
        win = state.get("win_window")
        if win is not None:
            self._win_window = deque((bool(v) for v in win), maxlen=self.window)
        reach = state.get("reach_window")
        if reach is not None:
            self._reach_window = deque((bool(v) for v in reach), maxlen=self.reach_window)
        hwin = state.get("honest_win_window")
        if hwin is not None:
            self._honest_win_window = deque((bool(v) for v in hwin), maxlen=self.reach_window)
        if state.get("best_goal_score") is not None:
            self.best_goal_score = int(state["best_goal_score"])
        if state.get("stopped") is not None:
            self.stopped = bool(state["stopped"])
