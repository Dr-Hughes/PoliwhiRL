"""Walk a verified route from a save state and write it as a SIL demo leg.

The trainer cannot learn a story beat it never samples (the egg aide was
p(action)=0.003 until a demo leg imitated the interaction). This drives the
real env with the ROM-map router (`tools/llm_agent/game.Game.routes`) through
an ordered list of target maps and saves every (observation, action, reward)
the env produced as an ``.npz`` the SIL loader accepts — see
``vec_ppo_agent._load_sil_demos``.

    uv run python -m tools.llm_agent.walk_leg \
        --config configs/stages/post_egg_v9.json \
        --state "Training Outputs/drive/pf_egg.state" \
        --goal ROUTE_32_POKECENTER_1F --goal UNION_CAVE_1F \
        --out "Training Outputs/llm_demos/post_egg_v9/egg_union_cave.npz"

The walk is deterministic (a fixed state and a fixed router), so a failed
goal is reported and the run stops there rather than wandering. Battle turns
are handled by mashing through trainer fights and running from wild ones; the
nurse is used when the PC is a goal. ``--target-flag`` stamps the story
checkpoint the leg is retired by; default ``-1`` (never retired) and always
passes through ``canonical_checkpoint`` unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from PoliwhiRL.environment.gym_env import (
    ACTIONS,
    OBS_RESIZE_FILTER_NAME,
    RAM_OBS_DIM,
)
from tools.llm_agent.game import Game, map_name


def _step(g, buf, btn):
    r = g.press(btn)
    buf["images"].append(r["image"])
    buf["ram"].append(r["ram"])
    buf["actions"].append(r["action"])
    buf["rewards"].append(r["reward"])
    return r


def _route_to(g, target):
    for r in g.routes():
        if r["to"] == target and r.get("steps") is not None:
            return r
    return None


def _escape_battle(g, buf, log):
    for _ in range(3):
        s = g.status()
        btype = (s.get("battle") or {}).get("type")
        if btype == "trainer":
            _step(g, buf, "a")
            _step(g, buf, "a")
            for _ in range(16):
                if g.status()["mode"] != "battle":
                    return "fight"
                _step(g, buf, "a")
            continue
        for b in ("down", "right", "a", "a"):
            r = _step(g, buf, b)
            if g.status()["mode"] != "battle":
                log.append({"btn": b, "sources": r["sources"]})
                return "run"
        _step(g, buf, "a")
    return "stuck"


# The one-hop map chain back to a nurse, for the walker's HP detour. The
# router resolves one map hop at a time, so a cave leg has to name each hop.
_TO_NURSE = {
    "UNION_CAVE_B1F": "UNION_CAVE_1F",
    "UNION_CAVE_1F": "ROUTE_32",
    "ROUTE_32": "ROUTE_32_POKECENTER_1F",
    "ROUTE_33": "UNION_CAVE_1F",
    "AZALEA_TOWN": "ROUTE_33",
}


def _hp_fraction(g):
    party = g.party()
    if not party:
        return 1.0
    live = [p for p in party if not p["egg"] and p["max_hp"] > 0]
    if not live:
        return 1.0
    return sum(p["hp"] for p in live) / sum(p["max_hp"] for p in live)


def _heal_up(g, buf, log):
    """Walk back one map hop at a time to the nurse and heal."""
    for _ in range(8):
        v = g.vars()
        m = map_name(v["map_bank"], v["map_num"])
        if any(r["to"] == "nurse" for r in g.routes()):
            return _nurse_heal(g, buf, log)
        hop = _TO_NURSE.get(m)
        if hop is None:
            return False
        if not _walk_to(g, buf, log, hop, 300, heal=False):
            return False
    return False


def _walk_to(g, buf, log, target, max_presses, heal=True):
    for _ in range(max_presses):
        v = g.vars()
        m = map_name(v["map_bank"], v["map_num"])
        s = g.status()
        if m == target:
            return True
        if s["mode"] == "battle":
            _escape_battle(g, buf, log)
            continue
        if s["mode"] != "walk":
            _step(g, buf, "a")
            continue
        if heal and _hp_fraction(g) < 0.45 and m in _TO_NURSE:
            print(f"  healing (hp {_hp_fraction(g):.2f})", flush=True)
            _heal_up(g, buf, log)
            continue
        r = _route_to(g, target)
        if r is None:
            print(f"  no route to {target} from {m} ({v['X']},{v['Y']})", flush=True)
            return False
        mv = r.get("first")
        if not mv:
            oe = s.get("on_exit") or {}
            mv = (oe.get("leave") or ["a"])[0]
        rec = _step(g, buf, mv)
        if rec["sources"]:
            log.append({"btn": mv, "sources": rec["sources"]})
    return False


def _nurse_heal(g, buf, log):
    for _ in range(30):
        r = next((x for x in g.routes() if x["to"] == "nurse"), None)
        if r is None:
            return False
        if r.get("steps") == 0 or not r.get("first"):
            break
        _step(g, buf, r["first"])
    _step(g, buf, "up")
    for _ in range(10):
        if _step(g, buf, "a")["sources"]:
            pass
        if g.status()["mode"] == "walk":
            return True
    return False


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", default="configs/stages/post_egg_v9.json")
    p.add_argument("--state", required=True, help="save state to start from")
    p.add_argument("--goal", action="append", default=[], help="map name, in order")
    p.add_argument("--out", required=True, help="demo .npz to write")
    p.add_argument("--max-presses", type=int, default=2000)
    p.add_argument("--target-flag", type=int, default=-1)
    p.add_argument(
        "--stagnation-steps",
        type=int,
        default=0,
        help="override stagnation_truncation_steps (0 = keep the config's)",
    )
    args = p.parse_args()

    overrides = {}
    if args.stagnation_steps:
        overrides["stagnation_truncation_steps"] = args.stagnation_steps
        overrides["episode_length"] = max(args.stagnation_steps * 2, 49152)
    g = Game(args.config, state_path=args.state, overrides=overrides or None)

    buf = {"images": [], "ram": [], "actions": [], "rewards": []}
    log = []
    reached = []
    try:
        for goal in args.goal:
            ok = _walk_to(g, buf, log, goal, args.max_presses)
            reached.append((goal, ok))
            if not ok:
                break
            v = g.vars()
            print(
                f"  reached {goal} at ({v['X']},{v['Y']}) after {len(buf['actions'])} presses",
                flush=True,
            )
            if goal.endswith("POKECENTER_1F"):
                healed = _nurse_heal(g, buf, log)
                print(f"  nurse_heal: {healed}", flush=True)
    finally:
        v = g.vars()
        print(
            "final:",
            map_name(v["map_bank"], v["map_num"]),
            v["X"],
            v["Y"],
            "presses:",
            len(buf["actions"]),
            "training_end:",
            g.training_end,
            flush=True,
        )
        print("milestones:", json.dumps(dict(reached)), flush=True)
        totals = {}
        for rec in log:
            for k, val in rec["sources"].items():
                totals[k] = round(totals.get(k, 0.0) + val, 2)
        print("reward totals:", json.dumps(totals), flush=True)
        if buf["actions"]:
            out = os.path.join(REPO, args.out)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez_compressed(
                out,
                images=np.stack(buf["images"]).astype(np.uint8),
                ram=np.stack(buf["ram"]).astype(np.float32),
                actions=np.asarray(buf["actions"], dtype=np.int64),
                rewards=np.asarray(buf["rewards"], dtype=np.float32),
                ram_dim=RAM_OBS_DIM,
                target_flag=int(args.target_flag),
                source="walk_leg",
                obs_resize_filter=OBS_RESIZE_FILTER_NAME,
                action_names=np.asarray(ACTIONS),
            )
            print(f"wrote {out}: {len(buf['actions'])} steps", flush=True)
        g.close()


if __name__ == "__main__":
    main()
