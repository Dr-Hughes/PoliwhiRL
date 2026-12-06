# -*- coding: utf-8 -*-
"""pre_falkner_v8 differs from pre_falkner_v7 only where the v8 plan says
(docs/plans/v8-gym-funnel/02-implementation.md, I5)."""
import os
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

V7 = "configs/stages/pre_falkner_v7.json"
V8 = "configs/stages/pre_falkner_v8.json"

EXPECTED_DIFF = {
    "output_base_dir": "./Training Outputs/pre_falkner_v8/",
    "load_checkpoint": "./Training Outputs/pre_falkner_v8/Checkpoints",
    "reverse_curriculum_ring": "log",
    "reverse_curriculum_interval": 64,
    "reverse_curriculum_horizon": 8192,
    "reverse_curriculum_milestone_rungs": True,
    "party_depth_level_reward": 6,
    "aux_outcome_class_balance": True,
}


@pytest.fixture(scope="module")
def merged():
    old = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        import main

        default = main.load_default_config()
        return {
            name: main.merge_configs(default, main.load_user_config(path))
            for name, path in (("v7", V7), ("v8", V8))
        }
    finally:
        os.chdir(old)


def test_v8_sets_exactly_the_planned_keys(merged):
    for key, value in EXPECTED_DIFF.items():
        assert merged["v8"][key] == value, key


def test_v8_differs_from_v7_only_in_planned_and_derived_keys(merged):
    v7, v8 = merged["v7"], merged["v8"]
    changed = {k for k in set(v7) | set(v8) if v7.get(k) != v8.get(k)}
    # Output paths derived from output_base_dir move with it.
    derived = {
        k
        for k in changed
        if isinstance(v8.get(k), str) and "pre_falkner_v8" in v8[k] and k not in EXPECTED_DIFF
    }
    assert changed - derived == set(EXPECTED_DIFF), changed - derived


def test_v8_keeps_v7_trust_region_and_goal_stop(merged):
    for key in ("ppo_target_kl", "ppo_learning_rate", "d_model", "mem_len", "goal_stop_enabled"):
        assert merged["v8"][key] == merged["v7"][key], key
    assert merged["v8"]["checkpoint"].startswith("./Training Outputs/pre_falkner_v8/")


def test_ring_and_rungs_construct_from_merged_config(merged):
    from PoliwhiRL.environment.rc_ring import LogSpacedRing, make_ring

    ring = make_ring(merged["v8"])
    assert isinstance(ring, LogSpacedRing) and ring.base == 64
    trainer = [m for m in merged["v8"]["story_milestones"] if m.get("type") == "trainer"]
    assert trainer and trainer[0]["trainer_class"] == 1
