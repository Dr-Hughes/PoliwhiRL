# -*- coding: utf-8 -*-
"""The episode event log (event_memory.EventLog), the observation's map id and
the auxiliary next-outcome loss. No emulator needed."""
import math
import unittest

import numpy as np
import torch

from PoliwhiRL.checkpoints import DERIVED_FLAG_TABLE
from PoliwhiRL.environment import obs_layout as L
from PoliwhiRL.environment.event_memory import EventLog

EV = {name: i for i, name in enumerate(L.EVENT_TYPES)}
OC = {name: i for i, name in enumerate(L.OUTCOME_CLASSES)}


def _vars(
    x=5,
    y=5,
    bank=24,
    num=4,
    facing=2,
    battle=0,
    script=False,
    flags=(),
    party=1,
    owned=1,
    key_items=0,
    enemy_hp=10,
):
    story = np.zeros(256, dtype=np.uint8)
    for f in flags:
        story[f // 8] |= 1 << (f % 8)
    return {
        "X": x,
        "Y": y,
        "map_bank": bank,
        "map_num": num,
        "player_direction": facing,
        "battle_type": battle,
        "script_active": script,
        "ui_byte": 0,
        "story_flags": story,
        "party_info": (party, 5, 20, 0),
        "pokedex_owned": owned,
        "key_items_count": key_items,
        "enemy_hp": enemy_hp,
        "enemy_max_hp": 10,
    }


def _slots(log, step):
    return np.asarray(log.encode(step)).reshape(L.EVENT_SLOTS, L.N_EVENT_FIELDS)


class TestEventLog(unittest.TestCase):
    def setUp(self):
        self.log = EventLog()
        self.log.observe(_vars(), "", 0, {})

    def step(self, button, step, counters=None, **kw):
        return self.log.observe(_vars(**kw), button, step, counters or {})

    def test_start_map_is_the_first_event(self):
        s = _slots(self.log, 0)
        self.assertEqual(s[0, 0], EV["map_entered"])
        self.assertEqual(s[0, 1], L.map_id(24, 4))
        self.assertEqual(s[1, 0], EV["empty"])

    def test_outcomes(self):
        self.assertEqual(self.step("down", 1, y=6), OC["moved"])
        self.assertEqual(self.step("down", 2, y=6), OC["bumped"])
        self.assertEqual(self.step("left", 3, y=6, facing=3), OC["turned"])
        self.assertEqual(self.step("left", 4, y=6, facing=3, num=5), OC["map_changed"])
        self.assertEqual(self.step("a", 5, y=6, facing=3, num=5, script=True), OC["script_started"])
        self.assertEqual(self.step("a", 6, y=6, facing=3, num=5, battle=1), OC["battle_started"])
        self.assertEqual(self.step("a", 7, y=6, facing=3, num=5, battle=1), OC["other"])

    def test_events_newest_first_with_ages(self):
        flag_num = DERIVED_FLAG_TABLE[3][0]
        self.step("up", 10, num=5)  # map entered
        self.step("a", 20, num=5, flags=(flag_num,))  # flag set
        s = _slots(self.log, 30)
        self.assertEqual(s[0, 0], EV["flag_set"])
        self.assertEqual(s[0, 5], 4)  # flag index 3, +1
        self.assertEqual(s[1, 0], EV["map_entered"])
        self.assertAlmostEqual(s[0, 4], math.log1p(10) / math.log1p(L.EVENT_AGE_SCALE), places=6)
        self.assertAlmostEqual(s[1, 4], math.log1p(20) / math.log1p(L.EVENT_AGE_SCALE), places=6)

    def test_battle_won_vs_ended_and_gains(self):
        self.step("a", 1, battle=1, enemy_hp=3)
        self.step("a", 2, battle=1, enemy_hp=0)
        self.step("a", 3)  # battle over, enemy fainted
        self.step("a", 4, battle=1, enemy_hp=7)
        self.step("a", 5, owned=2, party=2)  # caught it: ended, not won
        self.step("a", 6, owned=2, party=2, key_items=1)
        self.step("a", 7, owned=2, party=2, key_items=1, counters={"whiteouts": 1, "heals": 1})
        kinds = [int(k) for k in _slots(self.log, 8)[:, 0] if k]
        self.assertEqual(
            kinds,
            [
                EV["healed"],
                EV["whiteout"],
                EV["key_item_gained"],
                EV["mon_gained"],
                EV["battle_ended"],
                EV["battle_won"],
                EV["map_entered"],
            ],
        )

    def test_invalid_read_is_skipped(self):
        self.assertEqual(
            self.log.observe(_vars(bank=0, num=0), "up", 1, {}, valid=False), OC["other"]
        )
        self.assertEqual(int(_slots(self.log, 1)[1, 0]), EV["empty"])

    def test_fifo_keeps_the_newest(self):
        for i in range(1, L.EVENT_SLOTS + 10):
            self.step("up", i, num=1 + i % 2)
        s = _slots(self.log, 100)
        self.assertTrue(np.all(s[:, 0] == EV["map_entered"]))
        self.assertEqual(len(self.log.events), L.EVENT_SLOTS)

    def test_reset_clears(self):
        self.step("up", 1, num=5)
        self.log.reset()
        self.assertTrue(np.all(_slots(self.log, 2) == 0))


class TestMapId(unittest.TestCase):
    def test_range_and_unknown(self):
        self.assertEqual(L.map_id(0, 0), 0)
        self.assertEqual(L.map_id(30, 1), 0)
        self.assertEqual(L.map_id(24, 200), 0)
        ids = {L.map_id(b, n) for b in range(1, 27) for n in range(92)}
        self.assertEqual(len(ids), 26 * 92)
        self.assertLess(max(ids), L.MAP_VOCAB)
        self.assertGreater(min(ids), 0)


class TestAuxOutcomeLoss(unittest.TestCase):
    def _model(self, coef=1.0):
        from tests.test_entropy_grad_weight import _config
        from PoliwhiRL.models.PPO.ppo_model_implementation import PPOModel

        torch.manual_seed(0)
        return PPOModel((3, 8, 8), 7, dict(_config(0.0), aux_outcome_coef=coef))

    def test_targets_come_from_the_next_step_and_skip_episode_ends(self):
        from PoliwhiRL.models.PPO.ppo_model_implementation import OUTCOME_SLICE

        model = self._model()
        b, t = 2, 4
        ram = torch.zeros(b, t, L.OBS_DIM)
        outcome = torch.tensor([[0, 1, 2, 4], [0, 5, 1, 1]])
        ram[..., OUTCOME_SLICE] = torch.nn.functional.one_hot(outcome, L.N_OUTCOMES).float()
        data = {
            "states": torch.rand(b, t, 3, 8, 8) * 255,
            "ram_states": ram,
            "actions": torch.zeros(b, t, dtype=torch.long),
            "dones": torch.tensor([[False, False, False, False], [False, True, False, False]]),
        }
        model.actor_critic(data["states"], ram, None, reset_after=data["dones"])
        loss = model._aux_outcome_loss(data)
        hidden = model.actor_critic.last_hidden
        logits = model.actor_critic.predict_outcome(hidden[:, :-1], data["actions"][:, :-1])
        # Valid (row, t) pairs: all of row 0, row 1 except t=1 (episode ended).
        rows, cols = [0, 0, 0, 1, 1], [0, 1, 2, 0, 2]
        target = outcome[:, 1:][rows, cols]
        expected = torch.nn.functional.cross_entropy(logits[rows, cols], target)
        self.assertAlmostEqual(float(loss), float(expected), places=5)

    def test_zero_coefficient_disables(self):
        model = self._model(coef=0.0)
        ram = torch.zeros(1, 3, L.OBS_DIM)
        data = {
            "states": torch.zeros(1, 3, 3, 8, 8),
            "ram_states": ram,
            "actions": torch.zeros(1, 3, dtype=torch.long),
        }
        model.actor_critic(data["states"], ram)
        self.assertEqual(float(model._aux_outcome_loss(data)), 0.0)


if __name__ == "__main__":
    unittest.main()
