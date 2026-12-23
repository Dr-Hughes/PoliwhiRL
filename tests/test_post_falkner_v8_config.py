# -*- coding: utf-8 -*-
"""post_falkner_v8 keeps every pre_falkner_v8 setting (observation, model and
reward economy) and changes only the start, hand-over and measurement keys."""
import json
import os
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

PRE = "configs/stages/pre_falkner_v8.json"
POST = "configs/stages/post_falkner_v8.json"

PLANNED = {
    "output_base_dir",
    "load_checkpoint",
    "warm_start_from",
    "warm_start_archive",
    "warm_start_reset_value_head",
    "warm_start_curriculum",
    "checkpoint_story_rank_from",
    "frontier_lifelong_decay",
    "reverse_curriculum_interval",
    "state_path",
    "probe_state_path",
    "num_rollouts",
    "goal_stop_enabled",
    "goexplore_seed_fraction",
    "num_envs",
    "first_trainer_battle_reward",
    "first_trainer_battle_seeded_reward",
    "first_trainer_battle_win_reward",
    "first_trainer_battle_win_seeded_reward",
    "battle_decay_coef",
    "story_milestones",
    "continuation_probe_enabled",
    "continuation_probe_episode_length",
    "continuation_probe_goals",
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
            for name, path in (("pre", PRE), ("post", POST))
        }
    finally:
        os.chdir(old)


def test_only_planned_and_derived_keys_change(merged):
    pre, post = merged["pre"], merged["post"]
    changed = {k for k in set(pre) | set(post) if pre.get(k) != post.get(k)}
    derived = {
        k
        for k in changed
        if isinstance(post.get(k), str) and "post_falkner_v8" in post[k] and k not in PLANNED
    }
    assert changed - derived == PLANNED, changed - derived


def test_start_and_hand_over(merged):
    post = merged["post"]
    assert post["state_path"].endswith("post_falkner.state")
    assert post["probe_state_path"].endswith("start.state")
    assert post["load_checkpoint"] == ""  # so warm_start_from applies, then auto-resume
    assert post["warm_start_curriculum"] is False
    assert os.path.isfile(os.path.join(REPO_ROOT, post["state_path"]))


def test_ladder_reaches_past_slowpoke_well(merged):
    labels = [g["label"] for g in merged["post"]["continuation_probe_goals"]]
    for needed in ("Entered Slowpoke Well", "Cleared Slowpoke Well", "Beat Bugsy (Gym 2)"):
        assert needed in labels
    with open(os.path.join(REPO_ROOT, POST)) as fh:
        json.load(fh)
