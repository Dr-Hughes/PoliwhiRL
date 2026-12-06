# -*- coding: utf-8 -*-
"""Priced trainer milestones as reverse-curriculum rungs (v8 plan I2)."""

import types
import unittest

from PoliwhiRL.environment.rc_ring import LinearRing
from PoliwhiRL.environment.rewards import Rewards
from PoliwhiRL.environment.visit_archive import VisitArchive, trainer_rung_id
from tests.test_reward_economy_rebuild import _agent_stub
from tests.test_step_penalty import _base_config, _env_vars

FALKNER = trainer_rung_id(1)  # 524289


def _ev(bt=0, cls=0):
    ev = _env_vars(map_bank=10, map_num=7)
    ev["battle_type"] = bt
    ev["other_trainer_class"] = cls
    ev["enemy_hp"] = 20 if bt else 0
    return ev


class TestRewardsMilestoneFires(unittest.TestCase):
    def test_trainer_milestone_reported_on_its_fire_step_only(self):
        rw = Rewards(
            _base_config(
                story_milestones=[
                    {"type": "trainer", "trainer_class": 1, "label": "Battled Falkner", "reward": 5}
                ]
            )
        )
        rw.calculate_reward(_ev(), "a")
        self.assertEqual(rw.milestone_fires(), [])
        rw.calculate_reward(_ev(bt=2, cls=1), "a")
        self.assertEqual(rw.milestone_fires(), [FALKNER])
        rw.calculate_reward(_ev(bt=2, cls=1), "a")
        self.assertEqual(rw.milestone_fires(), [])  # one-shot, and per step
        # Not mixed into the flag-only list.
        self.assertNotIn(FALKNER, rw.checkpoint_fires())

    def test_unpriced_trainer_class_never_reported(self):
        rw = Rewards(
            _base_config(story_milestones=[{"type": "trainer", "trainer_class": 1, "reward": 5}])
        )
        rw.calculate_reward(_ev(), "a")
        rw.calculate_reward(_ev(bt=2, cls=56), "a")
        self.assertEqual(rw.milestone_fires(), [])


class TestAgentCompetence(unittest.TestCase):
    def _agent(self, enabled):
        return _agent_stub(
            rc_milestone_rungs=enabled,
            _milestone_trainer_rungs={FALKNER},
            rc_max_targets=4,
        )

    def _feed(self, a):
        # Flags 30/31 reliable; the Falkner battle rare and late.
        for i in range(10):
            ms = [[FALKNER, 20000]] if i < 2 else []
            ms.append([trainer_rung_id(56), 15000])  # unpriced: ignored
            a._record_honest_checkpoints([[30, 4000], [31, 9000]], [], ms)
        a._update_competence()

    def test_enabled_priced_trainer_rung_becomes_a_weak_target(self):
        a = self._agent(True)
        self._feed(a)
        self.assertAlmostEqual(a.checkpoint_competence[FALKNER], 0.2)
        self.assertNotIn(trainer_rung_id(56), a.checkpoint_competence)
        self.assertIn(FALKNER, a.rc_targets)
        self.assertIn(FALKNER, a.visit_archive.rc_targets())

    def test_disabled_ignores_milestone_fires(self):
        a = self._agent(False)
        self._feed(a)
        self.assertNotIn(FALKNER, a.checkpoint_competence)
        self.assertNotIn(FALKNER, a.rc_targets)


class TestGymEnvCapture(unittest.TestCase):
    def _env(self, enabled):
        from PoliwhiRL.environment.gym_env import PyBoyEnvironment

        e = types.SimpleNamespace()
        e._rc_enabled = True
        e._rc_milestone_rungs = enabled
        e._goexplore_snapshot_dir = "/unused"
        e._rc_states = LinearRing(4)
        e._rc_states.append({"state_bytes": b"s", "step": 900, "env_vars": {}})
        e._rc_captured_flags_this_episode = set()
        e._rc_maps_seen_this_episode = {(10 << 8) + 7}
        e.reward_calculator = types.SimpleNamespace(
            checkpoint_fires=lambda: [], milestone_fires=lambda: [FALKNER]
        )
        e.visit_archive = VisitArchive()
        e.visit_archive.set_rc_targets([FALKNER])
        e.saved = []
        e._save_frontier_state = lambda *a, **k: e.saved.append(
            (k["flag"], k["extra"]["rc_distance"])
        )
        e.steps = 1000
        e._last_env_vars = _ev(bt=2, cls=1)
        e.capture = types.MethodType(PyBoyEnvironment._maybe_capture_reverse_curriculum, e)
        return e

    def test_milestone_fire_captures_the_ring_when_enabled(self):
        e = self._env(True)
        e.capture()
        self.assertEqual(e.saved, [(FALKNER, 100)])

    def test_disabled_does_not_capture(self):
        e = self._env(False)
        e.capture()
        self.assertEqual(e.saved, [])


if __name__ == "__main__":
    unittest.main()
