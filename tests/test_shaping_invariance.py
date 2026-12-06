# -*- coding: utf-8 -*-
"""End-to-end invariance of the two potential-shaping sources through the
real per-step path (Rewards.calculate_reward), not just the helper functions
(tests/test_run_frontier_and_resources.py covers those).

v6/v7 honest episodes book about -1,000 per episode under frontier_potential
+ resource_potential. docs/v6-run-issues-2026-11-01.md issue 4 asked whether
that is a living cost that makes stagnation terminals attractive. It is not,
if the DISCOUNTED shaping return is path-independent: -gamma * Phi(first
observation) on every zero-bootstrap terminal. The large negative
undiscounted totals are then the expected bookkeeping of
sum_t (gamma - 1) * Phi_t, which the critic absorbs. These tests pin that
down with the domain balancer on and the stagnation watchdog ending the
episode, the configuration v7 trained with.
"""

import random
import unittest

from PoliwhiRL.environment.rewards import Rewards
from tests.test_step_penalty import _base_config, _env_vars

GAMMA = 0.999
KEYS = ("frontier_potential", "resource_potential")


def _rewards(**overrides):
    cfg = _base_config(
        ppo_gamma=GAMMA,
        run_frontier_potential_coef=25.0,
        run_frontier_potential_horizon=256,
        resource_potential_coef=20.0,
        domain_reward_balancing_enabled=True,
        frontier_novelty_bonus=1.0,
        stagnation_truncation_steps=40,
        battle_stagnation_truncation_steps=40,
        episode_length=10_000,
    )
    cfg.update(overrides)
    return Rewards(cfg)


def _step_vars(rng, step, walk):
    ev = _env_vars(x=4 + (step if walk else 0) % 40, y=3)
    ev["run_frontier_distance"] = rng.randint(0, 300)
    hp = rng.uniform(0.2, 1.0)
    ev["party_resources"] = (hp, rng.uniform(0.2, 1.0), hp, 0.5, 1 / 6)
    ev["party_info"] = (1, 5, max(1, int(20 * hp)), 0)
    ev["party_levels"] = (5,)
    return ev


def _shaping_per_step(rw, env_seq):
    """Per-step shaping reward (both sources), recovered from the
    cumulative breakdown so it is exactly what the step paid."""
    out, prev = [], 0.0
    for ev in env_seq:
        rw.calculate_reward(ev, "a")
        bd = rw.get_episode_breakdown()
        cur = sum(bd[k] for k in KEYS)
        out.append(cur - prev)
        prev = cur
        if rw.done:
            break
    return out


def _discounted(rewards, gamma=GAMMA):
    return sum(r * gamma**t for t, r in enumerate(rewards))


class TestShapingInvariance(unittest.TestCase):
    def _first_phi(self, ev):
        frac = min(ev["run_frontier_distance"], 256) / 256
        phi_f = 25.0 * (1 - frac)
        res = ev["party_resources"]
        phi_r = 20.0 * 0.5 * (res[0] + res[1])
        return phi_f + phi_r

    def test_stagnation_terminal_returns_minus_gamma_phi0_on_any_path(self):
        for seed in range(5):
            rng = random.Random(seed)
            rw = _rewards()
            # Stand still: no new cells, so the stagnation watchdog ends it.
            seq = [_step_vars(rng, t, walk=False) for t in range(200)]
            paid = _shaping_per_step(rw, seq)
            self.assertTrue(rw.done, "stagnation should have ended the episode")
            self.assertEqual(rw.truncation_cause, "stagnation")
            expected = -GAMMA * self._first_phi(seq[0])
            self.assertAlmostEqual(_discounted(paid), expected, places=6)
            # ...while the UNDISCOUNTED total is far more negative per step
            # held: that is the bookkeeping v6/v7 reported.
            self.assertLess(sum(paid), expected)

    def test_budget_truncation_keeps_the_last_potential(self):
        rng = random.Random(7)
        rw = _rewards(episode_length=30, stagnation_truncation_steps=10_000)
        seq = [_step_vars(rng, t, walk=True) for t in range(100)]
        paid = _shaping_per_step(rw, seq)
        self.assertEqual(rw.truncation_cause, "budget")
        T = len(paid)
        last = seq[T - 1]
        expected = GAMMA**T * self._first_phi(last) - GAMMA * self._first_phi(seq[0])
        self.assertAlmostEqual(_discounted(paid), expected, places=6)

    def test_potentials_bypass_the_domain_balancer(self):
        rng = random.Random(3)
        seq = [_step_vars(rng, t, walk=True) for t in range(30)]
        on = _shaping_per_step(_rewards(domain_reward_balancing_enabled=True), seq)
        off = _shaping_per_step(_rewards(domain_reward_balancing_enabled=False), seq)
        for a, b in zip(on, off):
            self.assertAlmostEqual(a, b, places=9)

    def test_whiteout_rebaseline_is_the_one_intended_break(self):
        """The heal on the warp home is not paid back, so the HP lost while
        fainting stays as a cost (rewards.py _resource_potential_shaping).
        The discounted return is then lower than the invariant value by
        about the potential the heal restored."""
        rw = _rewards(
            run_frontier_potential_coef=0.0, stagnation_truncation_steps=10_000, episode_length=6
        )
        seq = []
        for hp, bank_num in [
            (1.0, (24, 7)),
            (0.5, (24, 7)),
            (0.0, (24, 7)),
            (1.0, (24, 5)),
            (1.0, (24, 5)),
        ]:
            ev = _env_vars(x=4, y=3, map_bank=bank_num[0], map_num=bank_num[1])
            ev["party_resources"] = (hp, 1.0, hp, 1.0, 1 / 6)
            ev["party_info"] = (1, 5, int(20 * hp), 0)
            seq.append(ev)
        paid = _shaping_per_step(rw, seq)
        self.assertFalse(rw.done)
        # Phi = 10 * (hp + pp) per step: 20, 15, 10, 20, 20. Telescoping
        # without a terminal gives gamma^T * Phi_T - gamma * Phi_1 ...
        T = len(paid)
        telescoped = GAMMA**T * 20.0 - GAMMA * 20.0
        # ... minus the one transition the whiteout withholds: step 4
        # (index 3) would have paid gamma * 20 - 10 for the heal.
        withheld = GAMMA**3 * (GAMMA * 20.0 - 10.0)
        self.assertAlmostEqual(_discounted(paid), telescoped - withheld, places=6)
        self.assertEqual(paid[3], 0.0)


if __name__ == "__main__":
    unittest.main()
