# -*- coding: utf-8 -*-
"""post_egg_v9 keeps post_falkner_v8's geometry and reward economy, warm-starts
from its checkpoint, and prices the ladder past the Togepi egg so Slowpoke Well
is the first new rung."""

import glob
import json
import os
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

BASE = "configs/stages/post_falkner_v8.json"
STAGE = "configs/stages/post_egg_v9.json"

# The rungs the stage is gated on (docs/plans/v9-post-egg/00-plan.md).
GATED_MAPS = {(10, 13), (3, 37), (8, 7), (3, 40), (3, 41)}
GATED_FLAGS = {45, 43, 1214}
GATED_TRAINERS = {3}


@pytest.fixture(scope="module")
def merged():
    old = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        import main

        default = main.load_default_config()
        return {
            name: main.merge_configs(default, main.load_user_config(path))
            for name, path in (("base", BASE), ("stage", STAGE))
        }
    finally:
        os.chdir(old)


def test_warm_starts_from_post_falkner_v8(merged):
    stage = merged["stage"]
    assert (
        stage["load_checkpoint"] == ""
    )  # so warm_start_from applies, then auto-resume
    assert stage["warm_start_from"].rstrip("/").endswith("post_falkner_v8/Checkpoints")
    assert os.path.isfile(
        os.path.join(REPO_ROOT, stage["warm_start_from"], "actor_critic.pth")
    )
    assert os.path.isfile(os.path.join(REPO_ROOT, stage["warm_start_archive"]))
    assert stage["warm_start_curriculum"] is False
    assert stage["state_path"].endswith("post_falkner.state")
    assert os.path.isfile(os.path.join(REPO_ROOT, stage["state_path"]))


def test_resume_no_longer_wipes_the_reward_scaler(merged):
    assert merged["base"]["reset_reward_scaler_on_load"] is True
    assert merged["stage"]["reset_reward_scaler_on_load"] is False


def test_sil_demos_are_switched_on(merged):
    stage = merged["stage"]
    assert stage["sil_enabled"] is True
    assert stage["sil_demo_fraction"] > 0
    assert any("post_egg_v9" in p for p in stage["sil_demo_files"])


def test_every_demo_on_disk_matches_the_current_observation(merged):
    from PoliwhiRL.environment.gym_env import ACTIONS, RAM_OBS_DIM

    patterns = merged["stage"]["sil_demo_files"]
    paths = sorted(
        {p for pat in patterns for p in glob.glob(os.path.join(REPO_ROOT, pat))}
    )
    for path in paths:
        d = __import__("numpy").load(path)
        assert int(d["ram_dim"]) == RAM_OBS_DIM, path
        assert tuple(str(a) for a in d["action_names"]) == tuple(ACTIONS), path


def test_slowpoke_well_ladder_is_priced(merged):
    milestones = merged["stage"]["story_milestones"]
    maps = {(m["map_bank"], m["map_num"]) for m in milestones if m["type"] == "map"}
    flags = {m["flag_num"] for m in milestones if m["type"] == "flag"}
    trainers = {m["trainer_class"] for m in milestones if m["type"] == "trainer"}
    assert GATED_MAPS <= maps
    assert GATED_FLAGS <= flags
    assert GATED_TRAINERS <= trainers
    assert all(float(m["reward"]) > 0 for m in milestones)


def test_geometry_and_observation_are_untouched(merged):
    base, stage = merged["base"], merged["stage"]
    for key in (
        "num_envs",
        "ppo_update_frequency",
        "sequence_length",
        "mem_len",
        "d_model",
        "d_ram",
        "n_heads",
        "num_layers",
        "ram_hidden_dim",
        "scaling_factor",
        "battle_decay_coef",
    ):
        assert stage[key] == base[key], key
    with open(os.path.join(REPO_ROOT, STAGE)) as fh:
        json.load(fh)
