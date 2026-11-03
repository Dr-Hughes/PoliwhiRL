# -*- coding: utf-8 -*-
"""S3 acceptance tests for the v7 Falkner-split configs + handover manifest.

Fast: no training, no PyBoy stepping. All three stage configs are merged
IN-PROCESS through main.py's real loader functions (load_default_config /
load_user_config / merge_configs). load_default_config hardcodes
"./configs/default_configs", so every test runs with CWD = repo root.
"""
import json
import os
import sys

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

V6_CONFIG = "configs/stages/open_world_v6.json"
PRE_CONFIG = "configs/stages/pre_falkner_v7.json"
POST_CONFIG = "configs/stages/post_falkner_v7.json"
V6_INFO_PTH = "Training Outputs/open_world_v6/Checkpoints/info.pth"

# The 11 FLAT top-level geometry keys (plan fact 11).
GEOMETRY_KEYS = [
    "d_model",
    "num_layers",
    "n_heads",
    "mem_len",
    "d_ram",
    "ram_hidden_dim",
    "ppo_dropout",
    "map_id_dropout",
    "aux_outcome_coef",
    "scaling_factor",
    "use_grayscale",
]

# Decision D1 thresholds, exact key names the goal-stop reader implements.
GOAL_STOP_EXPECTED = {
    "goal_stop_enabled": True,
    "goal_stop_flags": [1213],
    "goal_stop_enter_milestones": [524289],
    "goal_stop_window": 10,
    "goal_stop_min_wins": 8,
    "goal_stop_min_total": 20,
    "goal_stop_reach_window": 100,
    "goal_stop_reach_min": 5,
}


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)


@pytest.fixture(scope="module")
def merged():
    """Merge v6/pre/post through main.py's real loaders with CWD = repo root."""
    old_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        import main

        default = main.load_default_config()
        out = {}
        for name, path in (("v6", V6_CONFIG), ("pre", PRE_CONFIG), ("post", POST_CONFIG)):
            out[name] = main.merge_configs(default, main.load_user_config(path))
    finally:
        os.chdir(old_cwd)
    return out


# ---- (a) PRE ---------------------------------------------------------------


def test_pre_num_rollouts(merged):
    assert merged["pre"]["num_rollouts"] == 4000


def test_pre_output_and_self_referential_checkpoint(merged):
    assert merged["pre"]["output_base_dir"] == "./Training Outputs/pre_falkner_v7/"
    assert merged["pre"]["load_checkpoint"] == "./Training Outputs/pre_falkner_v7/Checkpoints"
    assert merged["pre"]["goals"] == []


def test_pre_story_milestone_trainer_class_1_reward_5(merged):
    entries = [
        m
        for m in merged["pre"].get("story_milestones") or []
        if m.get("type") == "trainer" and int(m.get("trainer_class", -1)) == 1
    ]
    assert len(entries) == 1
    assert float(entries[0]["reward"]) == 5.0
    assert entries[0]["label"] == "Battled Falkner"


def test_pre_goal_stop_keys_exact_d1_values(merged):
    for key, expected in GOAL_STOP_EXPECTED.items():
        assert key in merged["pre"], f"missing goal-stop key {key}"
        assert merged["pre"][key] == expected, key


def test_pre_continuation_probe_disabled(merged):
    assert merged["pre"]["continuation_probe_enabled"] is False


# ---- (b) POST --------------------------------------------------------------


def test_post_load_checkpoint_literal_survives_merge(merged):
    # merge_configs must NOT remap load_checkpoint (plan fact 7).
    assert merged["post"]["load_checkpoint"] == "./Training Outputs/pre_falkner_v7/Checkpoints"
    assert merged["post"]["output_base_dir"] == "./Training Outputs/post_falkner_v7/"
    assert merged["post"]["num_rollouts"] == 2000


def test_post_rc_block(merged):
    cfg = merged["post"]
    assert cfg["reverse_curriculum_enabled"] is True
    assert cfg["reverse_curriculum_seed_fraction"] == 1.0
    assert cfg["rc_seed_manifests"] == ["./emu_files/manifests/post_falkner_rc.json"]


def test_post_manifest_schema_and_path_resolution(merged):
    manifests = merged["post"]["rc_seed_manifests"]
    assert manifests, "rc_seed_manifests must be non-empty"
    for pattern in manifests:
        # _seed_rc_pool resolves manifest patterns with glob.glob (CWD-relative).
        assert os.path.exists(pattern), pattern
    with open(manifests[0], "r") as f:
        data = json.load(f)
    assert isinstance(data, dict)
    captures = data["captures"]
    assert isinstance(captures, list) and len(captures) == 1
    cap = captures[0]
    assert set(cap) == {"flag", "rc_rank", "path"}
    assert isinstance(cap["flag"], int) and not isinstance(cap["flag"], bool)
    assert isinstance(cap["rc_rank"], int) and not isinstance(cap["rc_rank"], bool)
    assert isinstance(cap["path"], str)
    assert cap["flag"] == 45
    assert cap["rc_rank"] == 1
    # _seed_rc_pool resolves cap["path"] with os.path.exists / shutil.copyfile,
    # i.e. relative to the process CWD (repo root when training is launched).
    assert os.path.exists(cap["path"]), cap["path"]


def test_post_flag_45_in_derived_table_and_recordable():
    from PoliwhiRL.checkpoints import DERIVED_FLAG_TABLE, is_recordable_checkpoint

    assert 45 in {int(flag) for flag, _name in DERIVED_FLAG_TABLE}
    assert is_recordable_checkpoint(45) is True


def test_post_continuation_probe_enabled_with_state_path(merged):
    cfg = merged["post"]
    assert cfg["continuation_probe_enabled"] is True
    assert cfg["continuation_probe_state_path"] == "./emu_files/states/post_falkner.state"
    assert cfg["continuation_probe_frequency"] == 800
    assert len(cfg["continuation_probe_goals"]) == 11
    # v6's 11 continuation goals verbatim.
    assert cfg["continuation_probe_goals"] == merged["v6"]["continuation_probe_goals"]


def test_post_has_no_goal_stop_keys(merged):
    offenders = sorted(k for k in merged["post"] if k.startswith("goal_stop"))
    assert offenders == []


def test_post_story_milestones_match_pre(merged):
    assert merged["post"]["story_milestones"] == merged["pre"]["story_milestones"]


# ---- (c) GEOMETRY ----------------------------------------------------------


def test_geometry_equal_across_merged_pre_post_v6(merged):
    for key in GEOMETRY_KEYS:
        assert key in merged["pre"] and key in merged["post"] and key in merged["v6"], key
        assert merged["pre"][key] == merged["post"][key] == merged["v6"][key], key


def test_geometry_matches_v6_checkpoint_run_config(merged):
    if not os.path.exists(V6_INFO_PTH):
        pytest.skip("v6 run artefact absent (gitignored)")
    info = torch.load(V6_INFO_PTH, weights_only=False)
    run_config = info.get("run_config") or {}
    for key in GEOMETRY_KEYS:
        if key in run_config:
            assert merged["pre"][key] == run_config[key], key
            assert merged["post"][key] == run_config[key], key
    assert "param_count" in run_config
    assert run_config["param_count"] == 835431


# ---- (d) MILESTONE PARSE ---------------------------------------------------


def test_pre_milestones_price_trainer_rung_524289(merged):
    # Same parse rewards.py:215-233 runs at init (Rewards.__init__), plus the
    # rung-id arithmetic from visit_archive.trainer_rung_id.
    from PoliwhiRL.environment.rewards import Rewards
    from PoliwhiRL.environment.visit_archive import VisitArchive, trainer_rung_id

    rw = Rewards(dict(merged["pre"]), visit_archive=VisitArchive())
    assert trainer_rung_id(1) == 524289
    priced_rungs = {
        trainer_rung_id(cls): price for cls, price in rw._trainer_milestone_price.items()
    }
    assert 524289 in priced_rungs
    assert priced_rungs[524289] == 5.0
