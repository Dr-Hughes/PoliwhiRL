# -*- coding: utf-8 -*-
"""Battle decision block of the observation (v8): RAM.get_battle_block and
its slot in the RAM vector."""

import os
import unittest

from PoliwhiRL.environment import obs_layout as L
from PoliwhiRL.environment.RAM import (
    BATTLE_MOVE_FIELDS,
    PARTY_SLOT_FIELDS,
    EGG_SPECIES,
    effectiveness_feature,
    load_type_chart,
    type_effectiveness,
)
from tests.test_run_frontier_and_resources import _ram_with_party

ROM = "./emu_files/Pokemon - Crystal Version.gbc"

# Tackle (normal, 35), Growl (status), Ember (fire, 40), Gust (flying, 40)
MOVES = {33: (35, 35), 45: (0, 40), 52: (40, 25), 16: (40, 35)}
MOVE_TYPES = {33: 0, 45: 0, 52: 20, 16: 2}
# Fire vs Grass x2, Normal vs Rock x0.5, Normal vs Ghost x0
CHART = {(20, 22): 2.0, (0, 5): 0.5, (0, 8): 0.0}
NM, NP = len(BATTLE_MOVE_FIELDS), len(PARTY_SLOT_FIELDS)
ENEMY, OWN = 0xD206, 0xC62C


def _ram(mons, battle=False, enemy_types=(22, 22), own=None, items=()):
    ram = _ram_with_party(mons, MOVES)
    ram.move_types = MOVE_TYPES
    ram.type_chart = CHART
    mem = ram.pyboy.memory
    for i, mon in enumerate(mons):
        mem[0xDCD8 + i] = mon.get("species", 155)
    mem[0xD892] = len(items)
    for k, (item, qty) in enumerate(items):
        mem[0xD893 + 2 * k], mem[0xD894 + 2 * k] = item, qty
    mem[0xD893 + 2 * len(items)] = 0xFF
    if battle:
        mem[0xD22D] = 1
        mem[ENEMY + 0x1E], mem[ENEMY + 0x1F] = enemy_types
        o = own or {}
        mem[OWN] = o.get("species", 155)
        mem[OWN + 0x0D] = o.get("level", 5)
        mem[OWN + 0x1E], mem[OWN + 0x1F] = o.get("types", (20, 20))
        for j, (move, cur, ups) in enumerate(o.get("moves", [])):
            mem[OWN + 0x02 + j] = move
            mem[OWN + 0x08 + j] = (ups << 6) | cur
    return ram


def _split(block):
    moves = [block[j * NM : (j + 1) * NM] for j in range(4)]
    base = 4 * NM
    slots = [block[base + i * NP : base + (i + 1) * NP] for i in range(6)]
    return moves, slots, block[base + 6 * NP :]


class TestHelpers(unittest.TestCase):
    def test_effectiveness_feature(self):
        self.assertEqual(effectiveness_feature(1.0), 0.0)
        self.assertEqual(effectiveness_feature(2.0), 0.5)
        self.assertEqual(effectiveness_feature(4.0), 1.0)
        self.assertEqual(effectiveness_feature(0.25), -1.0)
        self.assertEqual(effectiveness_feature(0.0), -1.0)

    def test_dual_type_multiplies_and_same_type_counts_once(self):
        chart = {(20, 22): 2.0, (20, 23): 2.0}
        self.assertEqual(type_effectiveness(chart, 20, (22, 23)), 4.0)
        self.assertEqual(type_effectiveness(chart, 20, (22, 22)), 2.0)
        self.assertEqual(type_effectiveness(chart, 0, (22, 23)), 1.0)


class TestBattleBlock(unittest.TestCase):
    def test_length_matches_layout(self):
        ram = _ram([{"hp": 20, "max_hp": 20, "moves": [(33, 35, 0)]}])
        self.assertEqual(len(ram.get_battle_block()), L.N_BATTLE_BLOCK)
        self.assertEqual(L.N_BATTLE_BLOCK, 58)

    def test_zero_without_rom_tables(self):
        ram = _ram([{"hp": 20, "max_hp": 20, "moves": [(33, 35, 0)]}])
        ram.type_chart = None
        self.assertEqual(ram.get_battle_block(), (0.0,) * L.N_BATTLE_BLOCK)

    def test_outside_battle_moves_zero_party_visible(self):
        ram = _ram(
            [
                {"hp": 10, "max_hp": 20, "level": 12, "moves": [(52, 25, 0)]},
                {"hp": 0, "max_hp": 18, "level": 7, "moves": [(33, 35, 0)]},
            ],
            items=[(0x12, 3), (0x05, 9), (0x11, 2)],  # potion, poke ball, super potion
        )
        moves, slots, tail = _split(ram.get_battle_block())
        self.assertTrue(all(v == 0.0 for m in moves for v in m))
        self.assertEqual(slots[0], (1.0, 0.5, 0.0, 0.12, 0.0, 0.0))
        self.assertEqual(slots[1], (1.0, 0.0, 1.0, 0.07, 0.0, 0.0))
        self.assertEqual(slots[2], (0.0,) * NP)
        self.assertEqual(tail, (0.0, 0.5))  # 5 healing items / 10

    def test_in_battle_moves_effectiveness_stab_and_pp(self):
        ram = _ram(
            [{"hp": 20, "max_hp": 20, "level": 9, "moves": [(52, 25, 0)]}],
            battle=True,
            enemy_types=(22, 22),  # grass
            own={
                "level": 9,
                "types": (20, 20),  # fire
                "moves": [(52, 15, 1), (33, 35, 0), (45, 20, 0)],
            },
        )
        moves, slots, tail = _split(ram.get_battle_block())
        ember, tackle, growl, empty = moves
        self.assertEqual(ember[:4], (1.0, 40 / 120, 0.5, 1.0))
        self.assertAlmostEqual(ember[4], 15 / 30)  # PP-up: 25 + 5
        self.assertEqual(tackle[:4], (1.0, 35 / 120, 0.0, 0.0))
        self.assertEqual(growl, (0.0, 0.0, 0.0, 0.0, 0.5))
        self.assertEqual(empty, (0.0,) * NM)
        self.assertEqual(slots[0][4], 1.0)  # active
        self.assertEqual(tail[0], 0.09)

    def test_switch_candidate_best_effect_and_active_match(self):
        ram = _ram(
            [
                {"species": 155, "hp": 5, "max_hp": 20, "level": 8, "moves": [(33, 35, 0)]},
                {"species": 16, "hp": 20, "max_hp": 20, "level": 6, "moves": [(52, 25, 0)]},
                {"species": 19, "hp": 20, "max_hp": 20, "level": 4, "moves": [(52, 0, 0)]},
                {"species": 20, "hp": 20, "max_hp": 20, "level": 4, "moves": [(45, 40, 0)]},
            ],
            battle=True,
            enemy_types=(22, 22),
            own={"species": 155, "level": 8, "types": (20, 20), "moves": [(33, 35, 0)]},
        )
        _, slots, _ = _split(ram.get_battle_block())
        self.assertEqual([s[4] for s in slots[:4]], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(slots[0][5], 0.0)  # tackle vs grass: x1
        self.assertEqual(slots[1][5], 0.5)  # ember vs grass: x2
        self.assertEqual(slots[2][5], -1.0)  # ember out of PP
        self.assertEqual(slots[3][5], -1.0)  # status moves only

    def test_egg_slot_is_absent(self):
        ram = _ram(
            [
                {"hp": 20, "max_hp": 20, "moves": [(33, 35, 0)]},
                {"species": EGG_SPECIES, "hp": 0, "max_hp": 19, "moves": []},
            ]
        )
        _, slots, _ = _split(ram.get_battle_block())
        self.assertEqual(slots[1], (0.0,) * NP)

    def test_vector_carries_block_at_its_keys(self):
        from PoliwhiRL.environment.gym_env import _build_ram_vector
        from tests.test_step_penalty import _env_vars

        ev = dict(_env_vars(), script_byte=0, ui_byte=0)
        block = tuple(float(i) / 100 for i in range(L.N_BATTLE_BLOCK))
        ev["battle_block"] = block
        vec = _build_ram_vector(ev)
        start = L.FEATURE_INDEX["move0_damaging"]
        self.assertEqual(L.FEATURE_INDEX["heal_items"], start + L.N_BATTLE_BLOCK - 1)
        self.assertEqual(tuple(round(float(v), 4) for v in vec[start : start + 58]), block)
        # Absent key: zeros, not an error.
        del ev["battle_block"]
        vec = _build_ram_vector(ev)
        self.assertTrue((vec[start : start + 58] == 0).all())


@unittest.skipUnless(os.path.exists(ROM), "ROM not present")
class TestRomTables(unittest.TestCase):
    def test_chart_known_matchups(self):
        chart = load_type_chart(ROM)
        # FIRE>GRASS x2, WATER>FIRE x2, NORMAL>GHOST x0, ELECTRIC>GROUND x0,
        # GRASS>FLYING x0.5, ROCK>FLYING x2
        self.assertEqual(chart[(20, 22)], 2.0)
        self.assertEqual(chart[(21, 20)], 2.0)
        self.assertEqual(chart[(0, 8)], 0.0)
        self.assertEqual(chart[(23, 4)], 0.0)
        self.assertEqual(chart[(22, 2)], 0.5)
        self.assertEqual(chart[(5, 2)], 2.0)


if __name__ == "__main__":
    unittest.main()
