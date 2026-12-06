# -*- coding: utf-8 -*-
"""tools/funnel_report.py on a synthetic episode_data."""

import unittest

from PoliwhiRL.environment.visit_archive import trainer_rung_id
from tools.funnel_report import analyse, episode_records

LADDER = [
    ("Got Egg", "flag", 30),  # pre-set in this run: never fires
    ("Violet Gym", "map", (10, 7)),
    ("Battled Falkner", "trainer", 1),
    ("Beat Falkner", "flag", 1213),
    ("Azalea", "map", (8, 7)),
]


def _ep(flags=(), ms=(), maps=None, length=1000, final=(10, 5), seeded=False):
    return dict(
        flags=list(flags), ms=list(ms), maps=maps, length=length, final=final, seeded=seeded
    )


def _info(eps):
    return {
        "episode_data": {
            "episode_seeded": [e["seeded"] for e in eps],
            "episode_flag_fire_steps": [e["flags"] for e in eps],
            "episode_milestone_fire_steps": [e["ms"] for e in eps],
            "episode_behaviour": [
                {"map_first_steps": e["maps"], "hp_end": 0.5, "last_new_map_step": 100} for e in eps
            ],
            "episode_lengths": [e["length"] for e in eps],
            "episode_truncation_cause": ["stagnation"] * len(eps),
            "episode_final_map": [list(e["final"]) for e in eps],
            "episode_final_cell": [[1, 2]] * len(eps),
            "episode_whiteouts": [1] * len(eps),
        }
    }


class TestFunnelReport(unittest.TestCase):
    def setUp(self):
        gym = {"10:5": 1, "10:7": 200}
        eps = [
            _ep(maps={"10:5": 1}),  # stalls before the gym
            _ep(maps=gym),  # enters the gym, no battle
            _ep(maps=gym, ms=[[trainer_rung_id(1), 300]]),
            _ep(maps=gym, ms=[[trainer_rung_id(1), 300]], flags=[[1213, 500]]),
        ]
        self.res = analyse(episode_records(_info(eps)), LADDER, buckets=2)
        self.funnel = {r["rung"]: r for r in self.res["funnel"]}

    def test_status_and_reach(self):
        self.assertEqual(self.funnel["Got Egg"]["status"], "pre-set")
        self.assertEqual(self.funnel["Azalea"]["status"], "frontier")
        self.assertAlmostEqual(self.funnel["Violet Gym"]["reach_rate"], 0.75)
        self.assertAlmostEqual(self.funnel["Beat Falkner"]["reach_rate"], 0.25)

    def test_conversion_and_leg(self):
        b = self.funnel["Battled Falkner"]
        self.assertEqual(b["from"], "Violet Gym")
        self.assertAlmostEqual(b["conversion"], 2 / 3)
        self.assertEqual(b["median_leg_steps"], 100)
        self.assertAlmostEqual(self.funnel["Beat Falkner"]["conversion"], 0.5)

    def test_stall_groups(self):
        groups = {s["last_rung"]: s for s in self.res["stalls"]}
        self.assertEqual(groups["(none)"]["episodes"], 1)
        self.assertEqual(groups["Violet Gym"]["episodes"], 1)
        self.assertEqual(groups["Battled Falkner"]["episodes"], 1)
        self.assertEqual(groups["Beat Falkner"]["episodes"], 1)
        self.assertEqual(groups["Beat Falkner"]["median_steps_after"], 500)
        self.assertAlmostEqual(groups["Violet Gym"]["steps_since_new_map"], 900)

    def test_map_rungs_dropped_without_map_log(self):
        eps = [_ep(flags=[[1213, 5]])]
        res = analyse(episode_records(_info(eps)), LADDER)
        self.assertNotIn("Violet Gym", {r["rung"] for r in res["funnel"]})


if __name__ == "__main__":
    unittest.main()
