# -*- coding: utf-8 -*-
"""warm_start(restore_curriculum=False) carries the visit archive but not the
source run's competence window or reverse-curriculum targets."""

import os
import tempfile
import types
import unittest

import torch

from PoliwhiRL.agents.PPO.vec_ppo_agent import VecPPOAgent
from tests.test_reward_economy_rebuild import _agent_stub


class _Model:
    def __init__(self):
        self.actor_critic = torch.nn.Linear(2, 2)
        self.value_head_reset = False

    def reset_value_head(self):
        self.value_head_reset = True


def _source_dir():
    d = tempfile.mkdtemp()
    torch.save(torch.nn.Linear(2, 2).state_dict(), os.path.join(d, "actor_critic.pth"))
    info = {
        "visit_archive": _agent_stub().visit_archive.to_state(),
        "curriculum_state": {
            "honest_checkpoint_history": [[30, 31, 66]] * 10,
            "honest_fire_steps": {"66": [4000] * 10},
        },
    }
    torch.save(info, os.path.join(d, "info.pth"))
    return d


class TestWarmStartCurriculum(unittest.TestCase):
    def _agent(self):
        a = _agent_stub()
        a.model = _Model()
        a.device = "cpu"
        a.rc_exhausted = {}
        a._rc_frontier_yield = {}
        a._frontier_yield = {}
        for name in ("warm_start", "_restore_curriculum_state"):
            setattr(a, name, types.MethodType(getattr(VecPPOAgent, name), a))
        return a

    def test_default_restores_competence(self):
        d = _source_dir()
        a = self._agent()
        a.warm_start(d, archive_path=os.path.join(d, "info.pth"))
        self.assertEqual(len(a._honest_checkpoint_history), 10)
        self.assertIn(66, a._honest_fire_steps)

    def test_disabled_keeps_archive_but_not_competence(self):
        d = _source_dir()
        a = self._agent()
        a.warm_start(
            d,
            reset_value_head=False,
            archive_path=os.path.join(d, "info.pth"),
            restore_curriculum=False,
        )
        self.assertEqual(len(a._honest_checkpoint_history), 0)
        self.assertEqual(a._honest_fire_steps, {})
        self.assertTrue(a._archive_dirty)
        self.assertFalse(a.model.value_head_reset)


if __name__ == "__main__":
    unittest.main()
