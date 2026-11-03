# -*- coding: utf-8 -*-
"""v7 S2 -- rc_seed_manifests on fresh AND resumed runs.

Covers: fresh-run ingestion into the pool and snapshot dir; SKIP dedup
against the restored pool so --add_rollouts continuations stay idempotent
(no duplicate trajectory, no re-copy, no file deletion, printed note);
force-registration of manifest flags as RC targets with zero honest fires
(merged outside the honest-rate guard, so an empty window cannot drop
them); the existing map-rung exclusion preserved.

No emulator. Agent-stub construction follows tests/test_reward_economy_
rebuild.py: real VecPPOAgent methods bound onto a SimpleNamespace.
"""

import io
import json
import os
import tempfile
import types
import unittest
from collections import deque
from contextlib import redirect_stdout

from PoliwhiRL.agents.PPO.vec_ppo_agent import VecPPOAgent
from PoliwhiRL.environment.visit_archive import VisitArchive, map_rung_id


def _agent_stub(**over):
    a = types.SimpleNamespace()
    a.competence_window = 200
    a.competence_min_episodes = 4
    a._honest_checkpoint_history = deque(maxlen=200)
    a._honest_fire_steps = {}
    a.checkpoint_competence = {}
    a.rc_enabled = True
    a.rc_target_rate = 0.5
    a.rc_exit_rate = 0.5
    a.rc_max_targets = 2
    a.rc_frontier_enabled = False
    a.rc_frontier_max_rate = 0.05
    a.rc_frontier_min_seeded = 3
    a.rc_max_frontier_targets = 1
    a.rc_frontier_targets = []
    a._honest_map_history = deque(maxlen=200)
    a.rc_trajectories_per_flag = 2
    a.rc_outcome_window = 4
    a.rc_promote_rate = 0.6
    a.rc_demote_rate = 0.2
    a.rc_targets = []
    a.rc_pool = {}
    a.rc_level = {}
    a.rc_outcomes = {}
    a.rc_stats = {}
    a._rc_manifest_flags = set()
    a.episode = 0
    a.visit_archive = VisitArchive()
    a._archive_dirty = False
    for name in (
        "_record_honest_checkpoints",
        "_update_competence",
        "_rc_available_targets",
        "_rc_max_rank",
        "_pick_rc_snapshot",
        "_seed_rc_pool",
        "_ingest_rc_captures",
        "_record_rc_outcome",
        "_frontier_rungs",
        "_filter_rc_captures",
        "_honest_map_rates",
        "_map_rung_origin_ok",
        "_filter_map_rung_origins",
        "_prune_rc_pool_origins",
    ):
        setattr(a, name, types.MethodType(getattr(VecPPOAgent, name), a))
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _write_state(d, name, payload=b"dummy-state-bytes"):
    """Arbitrary bytes are fine: _seed_rc_pool is a file-level copy only."""
    p = os.path.join(d, name)
    with open(p, "wb") as f:
        f.write(payload)
    return p


def _write_manifest(d, name, captures):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        json.dump({"captures": captures}, f)
    return p


class TestSeedRcPoolManifests(unittest.TestCase):
    def test_fresh_run_ingestion(self):
        a = _agent_stub()
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "snap")
            os.makedirs(snap)
            src45 = _write_state(d, "post_falkner.state")
            src46 = _write_state(d, "other.state")
            man = _write_manifest(
                d,
                "m.json",
                [
                    {"flag": 45, "rc_rank": 1, "path": src45},
                    {"flag": 46, "rc_rank": 2, "path": src46},
                ],
            )
            with redirect_stdout(io.StringIO()):
                a._seed_rc_pool([man], snap)
            self.assertEqual(sorted(a.rc_pool), [45, 46])
            self.assertEqual(list(a.rc_pool[45][0]["caps"]), [1])
            self.assertEqual(list(a.rc_pool[46][0]["caps"]), [2])
            self.assertEqual(a.rc_level[45], 1)
            self.assertEqual(a._rc_manifest_flags, {45, 46})
            # Copies landed in the snapshot dir; the pool points at them.
            self.assertEqual(
                sorted(os.listdir(snap)),
                ["seed_other.state", "seed_post_falkner.state"],
            )
            p45 = a.rc_pool[45][0]["caps"][1]["path"]
            self.assertEqual(p45, os.path.join(snap, "seed_post_falkner.state"))
            self.assertTrue(os.path.isfile(p45))
            self.assertTrue(os.path.isfile(src45))  # the source is not moved

    def test_resumed_run_skips_duplicate_and_adds_new(self):
        a = _agent_stub()
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "snap")
            os.makedirs(snap)
            restored = _write_state(d, "restored.state", b"original")
            a.rc_pool = {
                45: [
                    {
                        "episode": 7,
                        "caps": {
                            1: {
                                "kind": "rc",
                                "flag": 45,
                                "rc_rank": 1,
                                "path": restored,
                            }
                        },
                    }
                ]
            }
            dup_src = _write_state(d, "dup.state", b"manifest-copy")
            new_src = _write_state(d, "new.state")
            man = _write_manifest(
                d,
                "m.json",
                [
                    {"flag": 45, "rc_rank": 1, "path": dup_src},
                    {"flag": 47, "rc_rank": 1, "path": new_src},
                ],
            )
            out = io.StringIO()
            with redirect_stdout(out):
                a._seed_rc_pool([man], snap)
            printed = out.getvalue()
            # Same (flag, rank): SKIPPED -- no duplicate trajectory, the
            # restored entry is kept, nothing deleted or re-copied.
            self.assertEqual(len(a.rc_pool[45]), 1)
            self.assertEqual(a.rc_pool[45][0]["episode"], 7)
            self.assertEqual(a.rc_pool[45][0]["caps"][1]["path"], restored)
            self.assertTrue(os.path.isfile(restored))
            self.assertTrue(os.path.isfile(dup_src))
            self.assertEqual(os.listdir(snap), ["seed_new.state"])
            self.assertIn("SKIPPED", printed)
            self.assertIn("flag=45", printed)
            self.assertIn("rank=1", printed)
            # The different flag is ADDED, and both flags register.
            self.assertEqual(len(a.rc_pool[47]), 1)
            self.assertEqual(a._rc_manifest_flags, {45, 47})

    def test_second_call_same_manifest_is_idempotent(self):
        a = _agent_stub()
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "snap")
            os.makedirs(snap)
            src = _write_state(d, "s.state")
            man = _write_manifest(
                d, "m.json", [{"flag": 45, "rc_rank": 1, "path": src}]
            )
            with redirect_stdout(io.StringIO()):
                a._seed_rc_pool([man], snap)
                first = a.rc_pool[45][0]["caps"][1]["path"]
                a._seed_rc_pool([man], snap)  # --add_rollouts continuation
            self.assertEqual(len(a.rc_pool[45]), 1)
            self.assertEqual(list(a.rc_pool[45][0]["caps"]), [1])
            self.assertEqual(a.rc_pool[45][0]["caps"][1]["path"], first)
            self.assertTrue(os.path.isfile(first))  # no eviction, no deletion
            self.assertEqual(a._rc_manifest_flags, {45})

    def test_map_rung_manifest_entry_is_skipped(self):
        a = _agent_stub()
        rung = map_rung_id(26, 2)
        self.assertGreaterEqual(rung, 1 << 20)
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "snap")
            os.makedirs(snap)
            src = _write_state(d, "map.state")
            man = _write_manifest(
                d, "m.json", [{"flag": rung, "rc_rank": 1, "path": src}]
            )
            with redirect_stdout(io.StringIO()):
                a._seed_rc_pool([man], snap)
            self.assertEqual(a.rc_pool, {})
            self.assertEqual(os.listdir(snap), [])
            self.assertEqual(a._rc_manifest_flags, set())

    def test_duplicate_registers_even_when_source_deleted(self):
        # Continuation whose manifest source state was deleted: the restored
        # pool holds its own copy, so the SKIP dedup must still register the
        # flag -- registration does not depend on source-file existence.
        a = _agent_stub()
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "snap")
            os.makedirs(snap)
            restored = _write_state(d, "restored.state")
            a.rc_pool = {
                45: [
                    {
                        "episode": 7,
                        "caps": {
                            1: {"kind": "rc", "flag": 45, "rc_rank": 1, "path": restored}
                        },
                    }
                ]
            }
            man = _write_manifest(
                d,
                "m.json",
                [{"flag": 45, "rc_rank": 1, "path": os.path.join(d, "deleted.state")}],
            )
            out = io.StringIO()
            with redirect_stdout(out):
                a._seed_rc_pool([man], snap)  # must not crash on missing source
            self.assertIn(45, a._rc_manifest_flags)  # handover target stays alive
            self.assertEqual(len(a.rc_pool[45]), 1)  # no new trajectory
            self.assertEqual(a.rc_pool[45][0]["caps"][1]["path"], restored)
            self.assertEqual(os.listdir(snap), [])
            self.assertIn("SKIPPED", out.getvalue())

    def test_missing_source_without_pool_entry_is_dropped(self):
        # No pool copy to fall back on: the capture is dropped with a printed
        # note and the flag is NOT registered.
        a = _agent_stub()
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "snap")
            os.makedirs(snap)
            man = _write_manifest(
                d,
                "m.json",
                [{"flag": 45, "rc_rank": 1, "path": os.path.join(d, "gone.state")}],
            )
            out = io.StringIO()
            with redirect_stdout(out):
                a._seed_rc_pool([man], snap)
            printed = out.getvalue()
            self.assertEqual(a.rc_pool, {})
            self.assertEqual(a._rc_manifest_flags, set())
            self.assertEqual(os.listdir(snap), [])
            self.assertIn("source path missing", printed)
            self.assertIn("flag 45", printed)
            self.assertIn("rank 1", printed)


class TestManifestFlagForceRegistration(unittest.TestCase):
    def _agent_with_pool(self, flag=45):
        a = _agent_stub()
        a._rc_manifest_flags = {flag}
        a.rc_pool = {
            flag: [
                {
                    "episode": 0,
                    "caps": {1: {"flag": flag, "rc_rank": 1, "path": "x"}},
                }
            ]
        }
        return a

    def test_zero_honest_fires_enters_targets_on_empty_window(self):
        a = self._agent_with_pool()
        a._update_competence()  # empty honest window: targets start as []
        self.assertIn(45, a.rc_targets)
        self.assertEqual(a.rc_level[45], 1)
        self.assertIn(45, a.visit_archive.rc_targets())
        self.assertIn(45, a._rc_available_targets())
        # Survives a second _update_competence.
        a._update_competence()
        self.assertIn(45, a.rc_targets)
        self.assertIn(45, a.visit_archive.rc_targets())

    def test_merge_keeps_a_promoted_level(self):
        a = self._agent_with_pool()
        a.rc_level[45] = 3
        a._update_competence()
        self.assertIn(45, a.rc_targets)
        self.assertEqual(a.rc_level[45], 3)  # setdefault does not clobber

    def test_forced_beyond_max_targets_with_honest_rates(self):
        a = self._agent_with_pool()
        for i in range(10):
            fired = [[27, 3500], [30, 4400]]
            if i == 0:
                fired.append([29, 3600])
            if i < 2:
                fired += [[31, 12000], [65, 13000]]
            a._record_honest_checkpoints(fired)
        a._update_competence()
        # Honest weak rungs fill rc_max_targets (2); the manifest flag rides
        # beyond them, and is not dropped by a second pass.
        self.assertEqual(a.rc_targets[:2], [31, 65])
        self.assertIn(45, a.rc_targets)
        self.assertEqual(len(a.rc_targets), 3)
        self.assertEqual(a.visit_archive.rc_targets(), {31, 65, 45})
        a._update_competence()
        self.assertIn(45, a.rc_targets)
        self.assertEqual(a.rc_level[45], 1)

    def test_resumed_continuation_end_to_end(self):
        a = _agent_stub()
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "snap")
            os.makedirs(snap)
            restored = _write_state(d, "restored.state")
            a.rc_pool = {
                45: [
                    {
                        "episode": 3,
                        "caps": {
                            1: {
                                "kind": "rc",
                                "flag": 45,
                                "rc_rank": 1,
                                "path": restored,
                            }
                        },
                    }
                ]
            }
            dup = _write_state(d, "dup.state")
            man = _write_manifest(
                d, "m.json", [{"flag": 45, "rc_rank": 1, "path": dup}]
            )
            with redirect_stdout(io.StringIO()):
                a._seed_rc_pool([man], snap)  # continuation re-seed: SKIPPED
            self.assertEqual(len(a.rc_pool[45]), 1)
            # The SKIPPED flag still force-registers as a target.
            a._update_competence()
            self.assertIn(45, a.rc_targets)
            self.assertIn(45, a.visit_archive.rc_targets())
            self.assertIn(45, a._rc_available_targets())


if __name__ == "__main__":
    unittest.main()
