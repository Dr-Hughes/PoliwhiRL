# -*- coding: utf-8 -*-
"""Class-balanced auxiliary outcome loss (v8)."""

import unittest

import torch

from PoliwhiRL.models.PPO.ppo_model_implementation import (
    balanced_accuracy,
    outcome_class_weights,
)


class TestOutcomeClassWeights(unittest.TestCase):
    def test_inverse_frequency_mean_one_absent_zero(self):
        t = torch.tensor([1] * 8 + [5] * 2)
        w = outcome_class_weights(t, 7, max_weight=100.0)
        self.assertAlmostEqual(float(w[1]), 10 / (2 * 8))
        self.assertAlmostEqual(float(w[5]), 10 / (2 * 2))
        self.assertEqual(float(w[0]), 0.0)
        self.assertAlmostEqual(float(w[t].mean()), 1.0, places=6)

    def test_cap(self):
        t = torch.tensor([1] * 999 + [5])
        w = outcome_class_weights(t, 7, max_weight=10.0)
        self.assertEqual(float(w[5]), 10.0)


class TestBalancedAccuracy(unittest.TestCase):
    def test_majority_guess_scores_one_over_k(self):
        t = torch.tensor([1] * 9 + [5])
        pred = torch.ones_like(t)
        self.assertAlmostEqual(balanced_accuracy(pred, t, 7), 0.5)
        self.assertAlmostEqual(balanced_accuracy(t.clone(), t, 7), 1.0)


if __name__ == "__main__":
    unittest.main()
