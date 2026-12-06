# -*- coding: utf-8 -*-
"""Run a trained checkpoint from save states and measure one segment
(v8 plan, M3).

Training runs take ~14 h; most questions are about one segment ("from Violet
Gym's entrance, how often does the policy start and win the Falkner battle,
and where does it stop?"). This tool answers them in minutes: it loads a
checkpoint's weights (and its visit archive, so the observation matches what
the policy trained against, as the in-training probes do), and runs N
episodes in parallel CPU processes from one or more save states, with no
gradient. Actions are sampled through PPOModel.get_action, the same path as
training rollouts (assisted behaviour policy by default; --base for the raw
policy).

Per episode it records: the start state, steps, truncation cause, final map
and cell, flags and milestone rungs fired (with steps), the cells visited
per map, and the battle ledger (battle_ledger.py). Output: one JSON file of
episode records plus a printed summary.

Example (the v8 baseline):

    uv run python tools/segment_eval.py \\
        --config configs/stages/pre_falkner_v7.json \\
        --checkpoint "Training Outputs/pre_falkner_v7/Checkpoints" \\
        --states "Training Outputs/pre_falkner_v7/goexplore_snapshots/*_b10_m7_*.state" \\
        --episodes 32 --max-steps 4096 --workers 16 \\
        --goal flag:1213 --goal rung:524289 --funnel 10:7 \\
        --out "Training Outputs/_analysis/v8/baseline_gym.json"
"""

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import get_context

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


# --------------------------------------------------------------------------- #
# Config                                                                       #
# --------------------------------------------------------------------------- #


def build_config(config_path, overrides=None):
    """The merged training config, made safe for evaluation: CPU, no
    Go-Explore / reverse-curriculum captures written, no recording."""
    from main import load_default_config, load_user_config, merge_configs

    cfg = merge_configs(load_default_config(), load_user_config(config_path))
    cfg.update(
        {
            "device": "cpu",
            "goexplore_enabled": False,
            "reverse_curriculum_enabled": False,
            "record": False,
        }
    )
    cfg.update(overrides or {})
    return cfg


def parse_goal(spec):
    kind, _, value = spec.partition(":")
    if kind not in ("flag", "rung", "map") or not value:
        raise argparse.ArgumentTypeError(f"bad goal {spec!r}: use flag:N, rung:N or map:BANK:NUM")
    if kind == "map":
        bank, num = (int(v) for v in value.split(":"))
        return (kind, (bank, num))
    return (kind, int(value))


def goal_label(goal):
    kind, value = goal
    return f"map:{value[0]}:{value[1]}" if kind == "map" else f"{kind}:{value}"


# --------------------------------------------------------------------------- #
# Worker                                                                       #
# --------------------------------------------------------------------------- #


def _run_episode(job):
    """One episode in a fresh process: returns its record."""
    import torch

    torch.set_num_threads(1)
    from PoliwhiRL.environment.gym_env import PyBoyEnvironment
    from PoliwhiRL.evaluator.model_evaluator import _load_actor_critic_only
    from PoliwhiRL.models.PPO import PPOModel

    cfg = dict(job["config"])
    cfg["state_path"] = job["state"]
    cfg["episode_seeded"] = True
    torch.manual_seed(job["seed"])
    import numpy as np

    np.random.seed(job["seed"])

    env = PyBoyEnvironment(cfg)
    try:
        if job.get("archive_state") is not None:
            env.visit_archive.load_state(job["archive_state"])
        cfg.setdefault("ram_obs_dim", env.ram_observation_shape()[0])
        model = PPOModel(env.output_shape(), env.action_space.n, cfg)
        _load_actor_critic_only(model, job["checkpoint"])
        model.actor_critic.eval()

        obs = env.reset()
        state, ram = obs["image"], obs["ram"]
        mems = model.init_mems(batch_size=1)
        steps = 0
        for steps in range(1, job["max_steps"] + 1):
            action, _lp, mems = model.get_action(
                state[None], ram[None], mems, assisted=not job["base"]
            )
            obs, _r, done, _t = env.step(action)
            state, ram = obs["image"], obs["ram"]
            if done:
                break
        rc = env.reward_calculator
        ev = env._last_env_vars or {}
        cells = {}
        for c in sorted(rc._cells_to_record):
            cells.setdefault(f"{int(c[0])}:{int(c[1])}", []).append([int(c[2]), int(c[3])])
        return {
            "state": os.path.basename(job["state"]),
            "seed": job["seed"],
            "steps": steps,
            "done": bool(rc.done),
            "truncation_cause": rc.truncation_cause or ("max_steps" if not rc.done else None),
            "final_map": [int(ev.get("map_bank", -1)), int(ev.get("map_num", -1))],
            "final_xy": [int(ev.get("X", -1)), int(ev.get("Y", -1))],
            "flag_fire_steps": [[int(f), int(s)] for f, s in rc.flag_fire_step_log],
            "milestone_fire_steps": [[int(m), int(s)] for m, s in rc.milestone_fire_step_log],
            "maps": sorted({f"{int(m[0])}:{int(m[1])}" for m in rc._maps_to_record}),
            "cells": cells,
            "battles": rc.get_episode_event_counts()["battles"],
            "whiteouts": int(rc.whiteouts),
        }
    finally:
        env.close()


# --------------------------------------------------------------------------- #
# Summary (pure; unit-tested)                                                  #
# --------------------------------------------------------------------------- #


def goal_hit(record, goal):
    kind, value = goal
    if kind == "flag":
        return any(f == value for f, _ in record["flag_fire_steps"])
    if kind == "rung":
        return any(m == value for m, _ in record["milestone_fire_steps"])
    return f"{value[0]}:{value[1]}" in record["maps"]


def summarise(records, goals, funnel_maps=()):
    """Aggregate episode records into a JSON-safe summary dict."""
    out = {"episodes": len(records), "by_state": {}, "goals": {}, "battles": {}, "funnels": {}}
    by_state = {}
    for r in records:
        by_state.setdefault(r["state"], []).append(r)
    for g in goals:
        hits = [r for r in records if goal_hit(r, g)]
        out["goals"][goal_label(g)] = {"hits": len(hits), "rate": len(hits) / max(1, len(records))}
    for state, rs in sorted(by_state.items()):
        out["by_state"][state] = {
            "episodes": len(rs),
            **{goal_label(g): sum(goal_hit(r, g) for r in rs) for g in goals},
        }
    causes = {}
    for r in records:
        causes[str(r["truncation_cause"])] = causes.get(str(r["truncation_cause"]), 0) + 1
    out["truncation_causes"] = causes
    battles = [b for r in records for b in r["battles"]]
    by_key = {}
    for b in battles:
        key = f"{b['map'][0]}:{b['map'][1]} type{b['type']} class{b['trainer_class']}"
        by_key.setdefault(key, []).append(b)
    for key, bs in sorted(by_key.items(), key=lambda kv: -len(kv[1])):
        outcomes = {}
        for b in bs:
            outcomes[b["outcome"]] = outcomes.get(b["outcome"], 0) + 1
        out["battles"][key] = {
            "n": len(bs),
            "outcomes": outcomes,
            "mean_top_level": sum(b["top_level"] for b in bs) / len(bs),
            "mean_hp_start": sum(b["hp_start"] for b in bs) / len(bs),
            "mean_enemy_level": sum(b["enemy_level"] for b in bs) / len(bs),
        }
    for bank, num in funnel_maps:
        key = f"{bank}:{num}"
        grid = {}
        entered = 0
        for r in records:
            cells = r["cells"].get(key)
            if not cells:
                continue
            entered += 1
            for x, y in cells:
                grid[f"{x},{y}"] = grid.get(f"{x},{y}", 0) + 1
        out["funnels"][key] = {"episodes_entered": entered, "cells": grid}
    return out


def print_summary(summary, funnel_maps=()):
    print(f"\n=== Segment eval: {summary['episodes']} episodes ===")
    for label, g in summary["goals"].items():
        print(f"  {label:<20} {g['hits']:>4} / {summary['episodes']}  ({g['rate']:.0%})")
    print(f"  truncation causes: {summary['truncation_causes']}")
    if summary["by_state"]:
        print("  per start state:")
        for state, s in summary["by_state"].items():
            rest = "  ".join(f"{k}={v}" for k, v in s.items() if k != "episodes")
            print(f"    {state:<44} n={s['episodes']:<3} {rest}")
    if summary["battles"]:
        print("  battles (map, type, trainer class): n, outcomes, top_lv, hp_in, enemy_lv")
        for key, b in summary["battles"].items():
            print(
                f"    {key:<26} n={b['n']:<4} {b['outcomes']}  top_lv {b['mean_top_level']:.1f}"
                f"  hp_in {b['mean_hp_start']:.2f}  enemy_lv {b['mean_enemy_level']:.1f}"
            )
    for bank, num in funnel_maps:
        f = summary["funnels"].get(f"{bank}:{num}") or {}
        cells = {tuple(int(v) for v in k.split(",")): n for k, n in (f.get("cells") or {}).items()}
        print(f"  funnel {bank}:{num} — episodes per cell (of {f.get('episodes_entered', 0)})")
        if not cells:
            continue
        mx, my = max(x for x, _ in cells), max(y for _, y in cells)
        print("        " + "".join(f"{x:>5}" for x in range(mx + 1)))
        for y in range(my + 1):
            row = "".join(f"{cells.get((x, y), '.'):>5}" for x in range(mx + 1))
            print(f"    {y:>3} {row}")


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def main(argv=None):
    p = argparse.ArgumentParser(description="Run a checkpoint from save states (v8 plan M3).")
    p.add_argument("--config", required=True, help="Training config the checkpoint used")
    p.add_argument(
        "--checkpoint", required=True, help="Directory with actor_critic.pth (+ info.pth)"
    )
    p.add_argument(
        "--states", required=True, action="append", help="State file or glob; repeatable"
    )
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=4096)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base", action="store_true", help="Raw policy instead of assisted behaviour")
    p.add_argument("--no-archive", action="store_true", help="Do not load the checkpoint archive")
    p.add_argument("--goal", action="append", type=parse_goal, default=[])
    p.add_argument("--funnel", action="append", default=[], metavar="BANK:NUM")
    p.add_argument("--out", default=None, help="JSON output path")
    args = p.parse_args(argv)

    states = sorted({s for pat in args.states for s in glob.glob(pat)})
    if not states:
        p.error("no state files matched --states")
    funnel_maps = [tuple(int(v) for v in f.split(":")) for f in args.funnel]
    config = build_config(args.config)

    archive_state = None
    info_path = os.path.join(args.checkpoint, "info.pth")
    if not args.no_archive and os.path.isfile(info_path):
        import torch

        from PoliwhiRL.environment.visit_archive import VisitArchive

        info = torch.load(info_path, map_location="cpu", weights_only=False)
        va = VisitArchive()
        va.load_state(info["visit_archive"])
        archive_state = va.to_state()

    jobs = [
        {
            "config": config,
            "state": states[i % len(states)],
            "seed": args.seed + i,
            "checkpoint": args.checkpoint,
            "max_steps": args.max_steps,
            "base": args.base,
            "archive_state": archive_state,
        }
        for i in range(args.episodes)
    ]
    print(
        f"segment_eval: {len(jobs)} episodes over {len(states)} states, "
        f"{args.workers} workers, max {args.max_steps} steps"
    )
    t0 = time.time()
    records = []
    with get_context("spawn").Pool(args.workers) as pool:
        for rec in pool.imap_unordered(_run_episode, jobs):
            records.append(rec)
            print(
                f"  [{len(records)}/{len(jobs)}] {rec['state']} steps={rec['steps']} "
                f"cause={rec['truncation_cause']} final={rec['final_map']} "
                f"battles={len(rec['battles'])} ({time.time() - t0:.0f}s)",
                flush=True,
            )
    summary = summarise(records, args.goal, funnel_maps)
    print_summary(summary, funnel_maps)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(
                {
                    "args": vars(args) | {"goal": [goal_label(g) for g in args.goal]},
                    "summary": summary,
                    "records": records,
                },
                f,
                indent=1,
                default=str,
            )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
