# -*- coding: utf-8 -*-
"""BattleLedger (v8 plan M1): one record per battle with a classified outcome."""

import unittest

from PoliwhiRL.environment.battle_ledger import BattleLedger
from PoliwhiRL.environment.rewards import Rewards
from tests.test_step_penalty import _base_config, _env_vars


def _ev(bt=0, enemy_hp=0, party_hp=20, hp_frac=1.0, trainer_class=0, enemy_level=0, bank=10, num=7):
    ev = _env_vars(map_bank=bank, map_num=num)
    ev["battle_type"] = bt
    ev["enemy_hp"] = enemy_hp
    ev["party_info"] = (2, 12, party_hp, 0)
    ev["party_levels"] = (12, 4)
    ev["party_resources"] = (hp_frac, 1.0, hp_frac, 1.0, 2 / 6)
    ev["other_trainer_class"] = trainer_class
    ev["battle_identity"] = (0.0,) * 4 + (enemy_level / 100.0, 1.0)
    return ev


def _feed(ledger, frames, catches=None):
    catches = catches or [0] * len(frames)
    for ev, c in zip(frames, catches):
        ledger.observe(ev, c)


class TestBattleLedger(unittest.TestCase):
    def test_trainer_win_with_late_class_and_level(self):
        led = BattleLedger()
        _feed(
            led,
            [
                _ev(),
                _ev(bt=2, enemy_hp=30),  # class/level not loaded yet
                _ev(bt=2, enemy_hp=30, trainer_class=1, enemy_level=9),
                _ev(bt=2, enemy_hp=0, trainer_class=1, enemy_level=9, hp_frac=0.4),
                _ev(bt=2, enemy_hp=25, trainer_class=1, enemy_level=13, hp_frac=0.3),
                _ev(bt=2, enemy_hp=0, trainer_class=1, enemy_level=13, hp_frac=0.2),
                _ev(hp_frac=0.2),
            ],
        )
        (rec,) = led.export()
        self.assertEqual(rec["outcome"], "won")
        self.assertEqual(rec["trainer_class"], 1)
        self.assertEqual(rec["enemy_level"], 9)  # first non-zero reading
        self.assertEqual(rec["ko"], 2)
        self.assertEqual(rec["map"], [10, 7])
        self.assertEqual((rec["lead_level"], rec["top_level"]), (12, 12))
        self.assertEqual((rec["hp_start"], rec["hp_end"]), (1.0, 0.2))
        self.assertEqual(rec["steps"], 5)

    def test_whiteout_from_fainting(self):
        led = BattleLedger()
        _feed(
            led,
            [
                _ev(bt=2, enemy_hp=30, trainer_class=1),
                _ev(bt=2, enemy_hp=30, trainer_class=1, party_hp=0, hp_frac=0.0),
                _ev(party_hp=0, hp_frac=0.0),
            ],
        )
        self.assertEqual(led.export()[0]["outcome"], "whiteout")

    def test_whiteout_when_exit_frame_already_healed(self):
        # Last battle frame was all-fainted; the first non-battle frame
        # reads healed HP (warp landed first). Still a whiteout.
        led = BattleLedger()
        _feed(led, [_ev(bt=1, enemy_hp=10), _ev(bt=1, enemy_hp=10, party_hp=0), _ev()])
        self.assertEqual(led.export()[0]["outcome"], "whiteout")

    def test_wild_ko_catch_and_flee(self):
        led = BattleLedger()
        _feed(led, [_ev(bt=1, enemy_hp=10), _ev(bt=1, enemy_hp=0), _ev()])
        _feed(led, [_ev(bt=1, enemy_hp=10), _ev(bt=1, enemy_hp=10), _ev()], catches=[0, 1, 1])
        _feed(led, [_ev(bt=1, enemy_hp=10), _ev()])
        self.assertEqual([r["outcome"] for r in led.export()], ["ko", "caught", "ended"])
        self.assertTrue(all(r["trainer_class"] == 0 for r in led.export()))

    def test_open_battle_exports_as_cut_without_closing(self):
        led = BattleLedger()
        _feed(led, [_ev(bt=2, enemy_hp=10, trainer_class=5)])
        self.assertEqual(led.export()[0]["outcome"], "cut")
        self.assertEqual(led.export()[0]["outcome"], "cut")  # idempotent
        _feed(led, [_ev(bt=2, enemy_hp=0, trainer_class=5), _ev()])
        self.assertEqual([r["outcome"] for r in led.export()], ["won"])

    def test_record_cap_and_reset(self):
        led = BattleLedger(max_records=2)
        for _ in range(3):
            _feed(led, [_ev(bt=1, enemy_hp=5), _ev()])
        self.assertEqual(len(led.export()), 2)
        self.assertEqual(led.dropped, 1)
        led.reset()
        self.assertEqual(led.export(), [])

    def test_wired_through_rewards_event_counts(self):
        rw = Rewards(_base_config())
        for ev in [_ev(), _ev(bt=1, enemy_hp=10), _ev(bt=1, enemy_hp=0), _ev()]:
            rw.calculate_reward(ev, "a")
        battles = rw.get_episode_event_counts()["battles"]
        self.assertEqual(len(battles), 1)
        self.assertEqual(battles[0]["outcome"], "ko")


if __name__ == "__main__":
    unittest.main()
