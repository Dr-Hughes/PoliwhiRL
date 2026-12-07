"""Reverse-curriculum bootstrap from first-honest recordings (2026-12-07).

A target whose pool is empty is filled once from its recording's replay;
filled, seeded, map-rung and unrecorded targets are left alone."""

import types

from PoliwhiRL.agents.PPO.vec_ppo_agent import VecPPOAgent


def _agent(tmp_path, targets, pool=None, recordings=None):
    calls = []
    ag = types.SimpleNamespace(
        rc_enabled=True,
        goexplore_enabled=True,
        config={"goexplore_snapshot_dir": str(tmp_path)},
        rc_targets=list(targets),
        rc_pool=dict(pool or {}),
        rc_level={},
        rc_trajectories_per_flag=8,
        rc_frontier_targets=[],
        episode=5,
        checkpoint_recordings=dict(recordings or {}),
    )

    def fake_replay(flag, actions, snap_dir):
        calls.append((flag, list(actions)))
        p = tmp_path / f"rc_{flag}_1.state"
        p.write_bytes(b"x")
        return [{"flag": flag, "rc_rank": 1, "path": str(p), "kind": "rc"}]

    ag._replay_rc_ring = fake_replay
    ag._filter_rc_captures = lambda caps, seeded, job: caps
    ag._ingest_rc_captures = lambda caps: VecPPOAgent._ingest_rc_captures(ag, caps)
    return ag, calls


def _rec(tmp_path, flag, seeded=False):
    path = tmp_path / f"{flag}.steps"
    path.write_text("# trajectory 0\n1\n2\n3\n")
    return {"flag": flag, "actions_path": str(path), "seeded": seeded}


def test_empty_target_is_filled_once(tmp_path):
    ag, calls = _agent(tmp_path, [45], recordings={45: _rec(tmp_path, 45)})
    VecPPOAgent._bootstrap_rc_from_recordings(ag)
    VecPPOAgent._bootstrap_rc_from_recordings(ag)
    assert calls == [(45, [1, 2, 3])]
    assert list(ag.rc_pool[45][0]["caps"]) == [1]
    assert ag.rc_level[45] == 1


def test_filled_seeded_and_unrecorded_targets_are_skipped(tmp_path):
    pool = {31: [{"episode": 1, "caps": {1: {"path": "p"}}}]}
    recs = {31: _rec(tmp_path, 31), 66: _rec(tmp_path, 66, seeded=True)}
    ag, calls = _agent(tmp_path, [31, 66, 1213], pool=pool, recordings=recs)
    VecPPOAgent._bootstrap_rc_from_recordings(ag)
    assert calls == []


def test_disabled_without_rc(tmp_path):
    ag, calls = _agent(tmp_path, [45], recordings={45: _rec(tmp_path, 45)})
    ag.rc_enabled = False
    VecPPOAgent._bootstrap_rc_from_recordings(ag)
    assert calls == []
