# -*- coding: utf-8 -*-
"""tools/behaviour_metrics.py: row building, alignment and summaries."""

import csv
import os
import tempfile
import unittest

from tools.behaviour_metrics import bucket_means, build_rows, print_summary, write_csv


def _info():
    battles = [
        {"type": 1, "outcome": "ended", "steps": 40, "hp_start": 1.0},
        {"type": 1, "outcome": "ko", "steps": 60, "hp_start": 1.0},
        {"type": 2, "outcome": "won", "steps": 200, "hp_start": 0.5},
        {"type": 1, "outcome": "cut", "steps": 10, "hp_start": 1.0},
    ]
    return {
        "episode_data": {
            "episode_seeded": [False, True, False],
            "episode_lengths": [1000, 2000, 4000],
            "episode_unique_maps": [3, 9, 5],
            "episode_wall_bumps": [10, 0, 40],
            "episode_walk_presses": [100, 0, 400],
            "episode_catches": [0, 1, 2],
            "episode_top3_levels": [[5], [9, 4], [7, 3, 2]],
            "episode_flag_fire_steps": [[[26, 50]], [], [[26, 40], [30, 900]]],
            # Shorter: a resume from a pre-ledger/pre-behaviour checkpoint.
            "episode_battles": [[], battles],
            "episode_behaviour": [
                {
                    "steps": 4000,
                    "exp_gained": 400,
                    "battle_steps": 310,
                    "balls_thrown": 4,
                    "overworld_steps": 3000,
                    "low_hp_overworld_steps": 300,
                    "first_catch_step": 77,
                }
            ],
            "episode_reward_sources": [{"frontier": 1.0}, {"frontier": 2.0}, {"frontier": 3.0}],
        }
    }


class TestBuildRows(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows(_info())

    def test_plain_series_and_derived(self):
        r0, _, r2 = self.rows
        self.assertEqual(r0["steps"], 1000.0)
        self.assertAlmostEqual(r0["wall_bump_rate"], 0.1)
        self.assertEqual(r2["top3_level"], 2.0)
        self.assertEqual(r0["top2_level"], 0.0)
        self.assertEqual(r2["deepest_flag"], 30)
        self.assertEqual(r2["deepest_flag_step"], 900.0)
        self.assertEqual(r2["reward_frontier"], 3.0)

    def test_short_series_align_from_end_and_stay_blank(self):
        r0, r1, r2 = self.rows
        self.assertNotIn("battles", r0)
        self.assertEqual(r1["battles"], 0)
        self.assertEqual(r2["battles"], 4)
        self.assertNotIn("exp_gained", r1)
        self.assertEqual(r2["exp_gained"], 400.0)

    def test_ledger_columns(self):
        r2 = self.rows[2]
        self.assertEqual((r2["wild_battles"], r2["trainer_battles"]), (3, 1))
        self.assertEqual((r2["wild_fled"], r2["wild_ko"]), (1, 1))
        self.assertAlmostEqual(r2["wild_flee_rate"], 0.5)  # the cut battle is excluded
        self.assertEqual(r2["trainer_win_rate"], 1.0)
        self.assertEqual(r2["trainer_hp_in"], 0.5)
        self.assertAlmostEqual(r2["mean_battle_steps"], 77.5)

    def test_behaviour_derived(self):
        r2 = self.rows[2]
        self.assertAlmostEqual(r2["exp_per_1k_steps"], 100.0)
        self.assertAlmostEqual(r2["catch_per_ball"], 0.5)
        self.assertAlmostEqual(r2["battle_time_share"], 310 / 4000)
        self.assertAlmostEqual(r2["low_hp_share"], 0.1)
        self.assertEqual(r2["steps"], 4000.0)  # episode_lengths wins over behaviour.steps


class TestOutputs(unittest.TestCase):
    def test_bucket_means_skip_blanks(self):
        rows = [{"x": 1.0}, {"x": None}, {"x": 3.0}, {}]
        self.assertEqual(bucket_means(rows, "x", 2), [1.0, 3.0])

    def test_summary_and_csv_run(self):
        rows = build_rows(_info())
        print_summary([r for r in rows if not r["seeded"]], 2, "Honest")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.csv")
            write_csv(rows, path)
            with open(path) as fh:
                got = list(csv.DictReader(fh))
        self.assertEqual(len(got), 3)
        self.assertEqual(got[0]["battles"], "")
        self.assertEqual(got[2]["exp_gained"], "400.0")


if __name__ == "__main__":
    unittest.main()
