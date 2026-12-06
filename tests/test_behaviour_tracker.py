# -*- coding: utf-8 -*-
"""Per-episode behaviour counters (behaviour_tracker.py)."""

import unittest

from PoliwhiRL.environment import obs_layout as L
from PoliwhiRL.environment.RAM import BATTLE_MOVE_FIELDS, EGG_SPECIES, PARTY_SLOT_FIELDS
from PoliwhiRL.environment.behaviour_tracker import BehaviourTracker

NM, NP = 4 * len(BATTLE_MOVE_FIELDS), len(PARTY_SLOT_FIELDS)


def _block(slots=(), best=0.0):
    """slots: list of (fainted, active)."""
    b = [0.0] * L.N_BATTLE_BLOCK
    for i, (fainted, active) in enumerate(slots):
        base = NM + i * NP
        b[base + PARTY_SLOT_FIELDS.index("present")] = 1.0
        b[base + PARTY_SLOT_FIELDS.index("fainted")] = float(fainted)
        b[base + PARTY_SLOT_FIELDS.index("active")] = float(active)
        b[base + PARTY_SLOT_FIELDS.index("best_effect")] = best if active else 0.0
    return tuple(b)


def _ev(
    bt=0,
    levels=(5,),
    species=(155,),
    exp=100,
    money=3000,
    balls=5,
    heal=2,
    hp=1.0,
    block=None,
    map_num=3,
    map_bank=24,
    script=False,
    menu=0,
):
    return {
        "battle_type": bt,
        "party_info": (len(levels), max(levels) if levels else 0, 20, exp),
        "party_levels": levels,
        "party_species": species,
        "party_resources": (hp, 1.0, hp, 1.0, 1 / 6),
        "money": money,
        "pokeball_count": balls,
        "heal_item_count": heal,
        "battle_block": block if block is not None else _block([(False, False)] * len(levels)),
        "map_bank": map_bank,
        "map_num": map_num,
        "menu_state": (menu, 0, 0, 0, 0),
        "script_active": script,
        "pokedex_seen": 3,
        "pokedex_owned": 1,
        "johto_badges": 0,
        "key_items_count": 1,
    }


class TestBehaviourTracker(unittest.TestCase):
    def setUp(self):
        self.t = BehaviourTracker()

    def feed(self, *evs, **kw):
        for ev in evs:
            self.t.observe(ev, **kw)
        return self.t.export()

    def test_starts_and_firsts_default(self):
        c = self.feed(_ev())
        self.assertEqual(c["money_start"], 3000)
        self.assertEqual(c["party_size_start"], 1)
        self.assertEqual(c["first_battle_step"], -1)
        self.assertEqual(c["overworld_steps"], 1)

    def test_exp_level_ups_and_first_step(self):
        c = self.feed(_ev(), _ev(exp=130), _ev(exp=160, levels=(6,)))
        self.assertEqual(c["exp_gained"], 60)
        self.assertEqual(c["level_ups"], 1)
        self.assertEqual(c["first_level_up_step"], 3)
        self.assertEqual(c["max_level_end"], 6)

    def test_party_join_does_not_count_exp_or_levels(self):
        c = self.feed(_ev(), _ev(levels=(5, 3), species=(155, 16), exp=200))
        self.assertEqual(c["exp_gained"], 0)
        self.assertEqual(c["level_ups"], 0)
        self.assertEqual(c["party_joins"], 1)
        self.assertEqual(c["party_size_max"], 2)
        self.assertEqual(c["first_party_grew_step"], 2)

    def test_evolution_but_not_reorder_or_hatch(self):
        c = self.feed(
            _ev(levels=(16, 5), species=(155, 16)),
            _ev(levels=(16, 5), species=(156, 16)),  # evolved
            _ev(levels=(5, 16), species=(16, 156)),  # reorder
        )
        self.assertEqual(c["evolutions"], 1)
        t = BehaviourTracker()
        t.observe(_ev(levels=(5, 1), species=(155, EGG_SPECIES)))
        t.observe(_ev(levels=(5, 1), species=(155, 175)))
        self.assertEqual(t.export()["evolutions"], 0)

    def test_battle_counts_switches_faints_and_items(self):
        two = (5, 7)
        sp = (155, 16)
        c = self.feed(
            _ev(levels=two, species=sp),
            _ev(1, two, sp, block=_block([(False, True), (False, False)], best=0.5)),
            _ev(1, two, sp, block=_block([(False, False), (False, True)])),  # voluntary
            _ev(1, two, sp, block=_block([(False, False), (True, True)])),  # faint
            _ev(1, two, sp, block=_block([(False, True), (True, False)])),  # forced
            _ev(1, two, sp, balls=4, heal=1, block=_block([(False, True), (True, False)])),
            _ev(0, two, sp, balls=4, heal=1),
            _ev(2, two, sp, balls=4, heal=1),
        )
        self.assertEqual(c["battles_wild"], 1)
        self.assertEqual(c["battles_trainer"], 1)
        self.assertEqual(c["switches_voluntary"], 1)
        self.assertEqual(c["switches_forced"], 1)
        self.assertEqual(c["faints"], 1)
        self.assertEqual(c["balls_thrown"], 1)
        self.assertEqual(c["heal_items_used"], 1)
        self.assertEqual(c["heal_items_used_in_battle"], 1)
        self.assertEqual(c["se_move_available_steps"], 1)
        self.assertEqual(c["battle_steps"], 6)
        self.assertEqual(c["trainer_battle_steps"], 1)
        self.assertEqual(c["first_battle_step"], 2)
        self.assertEqual(c["first_trainer_battle_step"], 8)
        self.assertEqual(c["first_switch_step"], 3)

    def test_money_spent_vs_whiteout_loss(self):
        t = BehaviourTracker()
        t.observe(_ev(money=3000))
        t.observe(_ev(money=2800))  # bought something
        t.observe(_ev(money=3100))  # won money
        t.observe(_ev(money=1550), whiteout=True)
        c = t.export()
        self.assertEqual(c["money_spent"], 200)
        self.assertEqual(c["money_gained"], 300)
        self.assertEqual(c["money_lost_whiteout"], 1550)
        self.assertEqual(c["first_whiteout_step"], 4)

    def test_time_split_low_hp_and_map_changes(self):
        c = self.feed(
            _ev(),
            _ev(script=True),
            _ev(menu=1),
            _ev(hp=0.1, map_num=4),
        )
        self.assertEqual(c["script_steps"], 1)
        self.assertEqual(c["menu_steps"], 1)
        self.assertEqual(c["overworld_steps"], 2)
        self.assertEqual(c["low_hp_overworld_steps"], 1)
        self.assertEqual(c["map_changes"], 1)
        self.assertAlmostEqual(c["min_party_hp_frac"], 0.1)

    def test_mart_visits_steps_and_menu(self):
        t = BehaviourTracker()
        t.observe(_ev(map_bank=26, map_num=3))  # Cherrygrove City
        t.observe(_ev(map_bank=26, map_num=4))  # Cherrygrove Mart: a visit
        t.observe(_ev(map_bank=26, map_num=4, menu=1))  # clerk's menu open
        t.observe(_ev(map_bank=26, map_num=3))
        t.observe(_ev(map_bank=26, map_num=5))  # Pokémon Center: not a shop
        c = t.export()
        self.assertEqual(c["mart_visits"], 1)
        self.assertEqual(c["mart_steps"], 2)
        self.assertEqual(c["mart_menu_steps"], 1)
        self.assertEqual(c["first_mart_visit_step"], 2)

    def test_map_first_steps_and_end_state(self):
        t = BehaviourTracker()
        t.observe(_ev(map_bank=26, map_num=3))
        t.observe(_ev(map_bank=26, map_num=4))
        t.observe(_ev(map_bank=26, map_num=3))
        t.observe(_ev(map_bank=26, map_num=5, hp=0.4, bt=1))
        t.observe(_ev(map_bank=26, map_num=5, hp=0.3))
        c = t.export()
        self.assertEqual(c["map_first_steps"], {"26:3": 1, "26:4": 2, "26:5": 4})
        self.assertEqual(c["maps_entered"], 3)
        self.assertEqual(c["last_new_map_step"], 4)
        self.assertAlmostEqual(c["hp_end"], 0.3)
        self.assertEqual(c["in_battle_end"], 0)
        # The export is a copy: later frames do not change it.
        t.observe(_ev(map_bank=8, map_num=7))
        self.assertNotIn("8:7", c["map_first_steps"])

    def test_first_catch_and_heal_from_running_counts(self):
        t = BehaviourTracker()
        t.observe(_ev(), catches=0, heals=0)
        t.observe(_ev(), catches=1, heals=0)
        t.observe(_ev(), catches=1, heals=1)
        c = t.export()
        self.assertEqual(c["first_catch_step"], 2)
        self.assertEqual(c["first_heal_step"], 3)

    def test_reset(self):
        self.feed(_ev(), _ev(exp=200))
        self.t.reset()
        self.assertEqual(self.t.export()["exp_gained"], 0)
        self.assertEqual(self.t.export()["steps"], 0)


class TestRewardsExport(unittest.TestCase):
    def test_event_counts_carry_behaviour(self):
        from PoliwhiRL.environment.rewards import Rewards
        from tests.test_step_penalty import _base_config, _env_vars

        rw = Rewards(_base_config())
        rw.calculate_reward(_env_vars(), "a")
        rw.calculate_reward(_env_vars(), "a")
        b = rw.get_episode_event_counts()["behaviour"]
        self.assertGreaterEqual(b["steps"], 1)


if __name__ == "__main__":
    unittest.main()
