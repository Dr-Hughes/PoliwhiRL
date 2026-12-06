# -*- coding: utf-8 -*-
"""Party-depth level reward (v8): level thresholds of the 2nd..Kth highest
non-egg party levels, paid separately from the total-level channel."""

import types
import unittest

from PoliwhiRL.environment.RAM import EGG_SPECIES, RAMManagement
from PoliwhiRL.environment.rewards import Rewards
from tests.test_step_penalty import _base_config, _env_vars


def _ev(levels):
    ev = _env_vars()
    ev["party_live_levels"] = tuple(levels)
    ev["party_info"] = (len(levels), sum(levels), 20, 0)
    return ev


def _run(rw, seq):
    for lv in seq:
        rw.calculate_reward(_ev(lv), "")
    return rw.get_episode_breakdown()["party_depth"]


class TestPartyDepth(unittest.TestCase):
    def _rw(self, **kw):
        cfg = _base_config(party_depth_level_reward=6.0, level_up_reward=0)
        cfg.update(kw)
        return Rewards(cfg)

    def test_second_mon_levels_pay_lead_levels_do_not(self):
        rw = self._rw()
        paid = _run(rw, [(12, 3), (13, 3), (14, 3), (14, 4), (14, 5)])
        self.assertAlmostEqual(paid, 12.0)  # two rank-2 thresholds, run-first

    def test_reorder_pays_nothing(self):
        self.assertAlmostEqual(_run(self._rw(), [(12, 5), (5, 12), (12, 5)]), 0.0)

    def test_catch_or_deposit_rebaselines(self):
        # Catching a lv 7 makes it the 2nd-highest: no pay for the catch itself.
        self.assertAlmostEqual(_run(self._rw(), [(12,), (12, 7), (12, 7, 3)]), 0.0)
        # ...but levelling it afterwards pays.
        self.assertAlmostEqual(_run(self._rw(), [(12,), (12, 7), (12, 8)]), 6.0)

    def test_third_rank_counts_and_ranks_beyond_k_do_not(self):
        rw = self._rw(party_depth_ranks=3)
        self.assertAlmostEqual(_run(rw, [(12, 6, 3, 2), (12, 6, 4, 2), (12, 6, 4, 3)]), 6.0)

    def test_disabled_by_default(self):
        rw = Rewards(_base_config(level_up_reward=0))
        self.assertAlmostEqual(_run(rw, [(12, 3), (12, 9)]), 0.0)

    def test_run_wide_decay_and_per_episode_dedup(self):
        from PoliwhiRL.environment.visit_archive import VisitArchive

        archive = VisitArchive()
        archive._milestone_fire_counts[("party_depth", 2004)] = 3
        rw = self._rw()
        rw.visit_archive = archive
        paid = _run(rw, [(12, 3), (12, 4), (12, 3), (12, 4)])
        # 1/sqrt(1+3) = 0.5 once; the re-cross in-episode pays nothing.
        self.assertAlmostEqual(paid, 3.0)


class TestLiveLevels(unittest.TestCase):
    def test_egg_slots_are_excluded(self):
        mem = {a: 0 for a in range(0xC000, 0xE000)}
        mem[0xDCD7] = 3
        species = [155, EGG_SPECIES, 16]
        levels = [12, 5, 4]
        for i in range(3):
            mem[0xDCD8 + i] = species[i]
            mem[0xDCDF + 0x30 * i + 0x1F] = levels[i]
        ram = RAMManagement(types.SimpleNamespace(memory=mem))
        self.assertEqual(ram.get_party_levels(), (12, 5, 4))
        self.assertEqual(ram.get_party_live_levels(), (12, 4))


if __name__ == "__main__":
    unittest.main()
