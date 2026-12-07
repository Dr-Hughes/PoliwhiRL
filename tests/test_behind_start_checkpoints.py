"""Behind-start checkpoints (2026-12-07).

A checkpoint flag unset at episode start but first reached (in the source
run's discovery log) before a flag the start already has is a skipped earlier
beat: it must not pay, and must stay out of flag_fire_step_log so competence
and the reverse curriculum never target it. Also covers the warm-start reset
of seeded archive provenance."""

import numpy as np

from PoliwhiRL.checkpoints import story_ranks_from_discovery_log
from PoliwhiRL.environment.rewards import Rewards
from PoliwhiRL.environment.visit_archive import VisitArchive


def _set(flags, f):
    flags = flags.copy()
    flags[f // 8] |= 1 << (f % 8)
    return flags


def _cfg(**overrides):
    cfg = {
        "episode_length": 1000,
        "step_penalty": 0.0,
        "reward_clip": 50,
        "flag_reopens_novelty": False,
        "checkpoint_progress_reward": 10,
        "flag_progress_reward": 10,
    }
    cfg.update(overrides)
    return cfg


def test_story_ranks_follow_first_reach_order():
    log = [
        {"type": "flag", "key": 30, "rollout_idx": 300, "step": 40000},
        {"type": "map", "key": "24:5", "rollout_idx": 1, "step": 1},
        {"type": "flag", "key": 39, "rollout_idx": 589, "step": 6000},
        {"type": "flag", "key": 66, "rollout_idx": 624, "step": 27489},
        {"type": "flag", "key": 31, "rollout_idx": 624, "step": 27234},
        {"type": "flag", "key": 1213, "rollout_idx": 2092, "step": 41164},
        {"type": "flag", "key": 39, "rollout_idx": 900, "step": 10},  # later repeat
        {"type": "flag", "key": 26, "rollout_idx": 5, "step": 5},  # not recordable
    ]
    ranks = story_ranks_from_discovery_log(log)
    assert sorted(ranks, key=ranks.get) == [30, 39, 31, 66, 1213]


def test_behind_start_flag_pays_nothing_and_is_logged_apart():
    ranks = {"30": 0, "39": 1, "31": 2, "66": 3, "1213": 4}
    rw = Rewards(_cfg(checkpoint_story_rank=ranks))
    start = np.zeros(256, dtype=np.uint8)
    for f in (30, 31, 66, 1213):
        start = _set(start, f)
    rw._global_flag_progress_bonus(start)  # baseline: depth = rank of 1213
    paid = rw._global_flag_progress_bonus(_set(start, 39))
    assert paid == 0.0
    assert rw.flag_fire_step_log == []
    assert [f for f, _ in rw.behind_flag_fire_step_log] == [39]
    assert rw.checkpoint_fires() == []
    beh = rw.get_episode_event_counts()["behaviour"]
    assert [f for f, _ in beh["behind_flag_fire_steps"]] == [39]


def test_forward_and_unranked_flags_still_pay():
    ranks = {"30": 0, "39": 1, "31": 2}
    rw = Rewards(_cfg(checkpoint_story_rank=ranks))
    start = _set(np.zeros(256, dtype=np.uint8), 30)
    rw._global_flag_progress_bonus(start)
    # 39 ranks above the start depth (30): forward progress, pays.
    assert rw._global_flag_progress_bonus(_set(start, 39)) > 0
    # 45 was never reached in the source run: unranked, always forward.
    flags = _set(_set(start, 39), 45)
    assert rw._global_flag_progress_bonus(flags) > 0
    assert [f for f, _ in rw.flag_fire_step_log] == [39, 45]
    assert rw.behind_flag_fire_step_log == []


def test_without_ranks_behaviour_is_unchanged():
    rw = Rewards(_cfg())
    start = _set(np.zeros(256, dtype=np.uint8), 1213)
    rw._global_flag_progress_bonus(start)
    assert rw._global_flag_progress_bonus(_set(start, 39)) > 0
    assert [f for f, _ in rw.flag_fire_step_log] == [39]


def test_reset_seeded_provenance_keeps_cells_and_honest_counts():
    va = VisitArchive()
    st = va.to_state()
    st["seeded_map_counts"] = {(24, 5): 7}
    st["honest_map_counts"] = {(10, 7): 3}
    st["cells"] = {(10, 7, 1, 1): 2}
    va.load_state(st)
    va._seeded_checkpoint_fire_counts[66] = 5
    va._honest_checkpoint_fire_counts[66] = 9
    va.reset_seeded_provenance()
    assert va.checkpoint_fire_counts(seeded=True) == {}
    assert va.checkpoint_fire_counts(seeded=False) == {66: 9}
    assert va.map_counts(seeded=True) == {}
    assert va.map_counts(seeded=False) == {(10, 7): 3}
    assert va.n_cells_seen() == 1


def test_baseline_seeded_by_burst_detector_still_sets_depth():
    """In the env the burst detector sees the flags first; the depth must
    still be computed (the first post-Falkner launch missed this)."""
    ranks = {"20": 0, "1213": 1}
    rw = Rewards(_cfg(checkpoint_story_rank=ranks, corrupt_flag_burst=3))
    start = _set(np.zeros(256, dtype=np.uint8), 1213)
    assert rw._flag_burst_detected(start) is False
    rw._global_flag_progress_bonus(start)
    assert rw._global_flag_progress_bonus(_set(start, 20)) == 0.0
    assert [f for f, _ in rw.behind_flag_fire_step_log] == [20]
