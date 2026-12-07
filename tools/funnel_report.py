# -*- coding: utf-8 -*-
"""Story funnel and stall report: where episodes stop, and in what state.

For each episode the report finds which rungs of a story ladder it reached
and when (flag fires from ``episode_flag_fire_steps``, map first entries
from the behaviour tracker's ``map_first_steps``, priced trainer battles
from ``episode_milestone_fire_steps``). It then prints:

* **Funnel**: per rung, the share of episodes reaching it, the conversion
  from the previous live rung, and the median steps of that leg.
* **Trend**: reach rate per rung over equal episode buckets (oldest first).
* **Stalls**: episodes grouped by the last rung they reached. Per group:
  how many, how long they ran on after it, why they ended, where they ended
  (final map and cell), and their end state (party HP, lead attack PP, able
  share, whiteouts, still in battle, steps since the last new map).

Rungs that no episode reaches but a later rung is reached are marked
``pre-set``: the start state already has them (a post-Falkner start never
fires flag 30). Rungs past the deepest reached rung are the frontier.

Usage:
    uv run python tools/funnel_report.py <info.pth> [--config cfg.json]
        [--seeded | --all] [--buckets 4] [--json out.json]

The ladder is the config's ``continuation_probe_goals`` + ``probe_goals``
(flag, map and trainer goals; deduplicated, in order) when ``--config`` is
given, else ``DEFAULT_LADDER`` (New Bark Town to Goldenrod). Honest episodes
only by default (AGENTS.md).
"""

import argparse
import collections
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PoliwhiRL.environment.visit_archive import trainer_rung_id  # noqa: E402

# (label, kind, key): kind "flag" -> flag number; "map" -> (bank, num);
# "trainer" -> trainer class. Story order.
DEFAULT_LADDER = [
    ("Got Mystery Egg", "flag", 30),
    ("Gave Egg To Elm", "flag", 31),
    ("Catching Tutorial", "flag", 65),
    ("Learned To Catch", "flag", 66),
    ("Violet City", "map", (10, 5)),
    ("Sprout Tower", "map", (3, 1)),
    ("Got Flash", "flag", 20),
    ("Violet Gym", "map", (10, 7)),
    ("Battled Falkner", "trainer", 1),
    ("Beat Falkner", "flag", 1213),
    ("Got Togepi Egg", "flag", 45),
    ("Route 32 Pokémon Centre", "map", (10, 13)),
    ("Union Cave 1F", "map", (3, 37)),
    ("Route 33", "map", (8, 6)),
    ("Azalea Town", "map", (8, 7)),
    ("Kurt's House", "map", (8, 4)),
    ("Slowpoke Well B1F", "map", (3, 40)),
    ("Cleared Slowpoke Well", "flag", 43),
    ("Azalea Gym", "map", (8, 5)),
    ("Battled Bugsy", "trainer", 3),
    ("Beat Bugsy", "flag", 1214),
    ("Ilex Forest", "map", (3, 52)),
    ("Herded Farfetch'd", "flag", 41),
    ("Got Cut", "flag", 16),
    ("Route 34", "map", (11, 1)),
    ("Goldenrod City", "map", (11, 2)),
]


def ladder_from_config(path):
    from main import load_user_config

    cfg = load_user_config(path)
    out, seen = [], set()
    for g in list(cfg.get("continuation_probe_goals") or []) + list(cfg.get("probe_goals") or []):
        t = g.get("type")
        if t == "flag":
            item = (g.get("label", f"flag {g['flag_num']}"), "flag", int(g["flag_num"]))
        elif t == "map":
            item = (
                g.get("label", f"map {g['map_bank']}:{g['map_num']}"),
                "map",
                (int(g["map_bank"]), int(g["map_num"])),
            )
        elif t == "trainer":
            item = (
                g.get("label", f"trainer {g['trainer_class']}"),
                "trainer",
                int(g["trainer_class"]),
            )
        else:
            continue
        if item[1:] not in seen:
            seen.add(item[1:])
            out.append(item)
    return out


def _aligned(series, n):
    """Align a series that may start partway through a run to the last n
    episodes (earlier rows None)."""
    series = list(series or [])
    if len(series) >= n:
        return series[-n:]
    return [None] * (n - len(series)) + series


def episode_records(info):
    ed = info.get("episode_data", info)
    seeded = list(ed.get("episode_seeded") or [])
    n = len(seeded)
    cols = {
        "flags": _aligned(ed.get("episode_flag_fire_steps"), n),
        "milestones": _aligned(ed.get("episode_milestone_fire_steps"), n),
        "behaviour": _aligned(ed.get("episode_behaviour"), n),
        "length": _aligned(ed.get("episode_lengths"), n),
        "trunc": _aligned(ed.get("episode_truncation_cause"), n),
        "final_map": _aligned(ed.get("episode_final_map"), n),
        "final_cell": _aligned(ed.get("episode_final_cell"), n),
        "whiteouts": _aligned(ed.get("episode_whiteouts"), n),
    }
    recs = []
    for i in range(n):
        beh = cols["behaviour"][i] or {}
        recs.append(
            {
                "episode": i,
                "seeded": bool(seeded[i]),
                "flags": {int(f): int(s) for f, s in (cols["flags"][i] or [])},
                "milestones": {int(r): int(s) for r, s in (cols["milestones"][i] or [])},
                "maps": beh.get("map_first_steps"),  # None before the tracker logged it
                "behaviour": beh,
                "length": cols["length"][i],
                "trunc": cols["trunc"][i],
                "final_map": cols["final_map"][i],
                "final_cell": cols["final_cell"][i],
                "whiteouts": cols["whiteouts"][i],
            }
        )
    return recs


def reach_step(rec, rung):
    """Step the episode reached ``rung``; None if not reached, "na" if the
    episode carries no data for this kind of rung."""
    _label, kind, key = rung
    if kind == "flag":
        return rec["flags"].get(key)
    if kind == "trainer":
        return rec["milestones"].get(trainer_rung_id(key))
    if kind == "map":
        if rec["maps"] is None:
            return "na"
        return rec["maps"].get(f"{key[0]}:{key[1]}")
    return "na"


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def analyse(recs, ladder, buckets=4):
    # Per-rung reach steps; drop rungs no episode can report.
    table = {}
    for rung in ladder:
        steps = [reach_step(r, rung) for r in recs]
        if all(s == "na" for s in steps):
            continue
        table[rung] = [None if s == "na" else s for s in steps]
    rungs = list(table)
    reached_any = [any(s is not None for s in table[r]) for r in rungs]
    deepest = max((i for i, ok in enumerate(reached_any) if ok), default=-1)
    status = {}
    for i, r in enumerate(rungs):
        if reached_any[i]:
            status[r] = "live"
        elif i < deepest:
            status[r] = "pre-set"
        else:
            status[r] = "frontier"
    live = [r for r in rungs if status[r] == "live"]
    n = len(recs)

    funnel = []
    prev = None
    for r in rungs:
        steps = table[r]
        reached = [s is not None for s in steps]
        row = {
            "rung": r[0],
            "status": status[r],
            "reach_rate": sum(reached) / n if n else 0.0,
            "reached": sum(reached),
        }
        if status[r] == "live" and prev is not None:
            ps = table[prev]
            both = [(a, b) for a, b in zip(ps, steps) if a is not None]
            row["from"] = prev[0]
            row["conversion"] = (
                sum(1 for _a, b in both if b is not None) / len(both) if both else None
            )
            row["median_leg_steps"] = _median([b - a for a, b in both if b is not None and b >= a])
        row["median_step"] = _median(steps)
        funnel.append(row)
        if status[r] == "live":
            prev = r

    # Trend over equal buckets.
    trend = {}
    if n:
        size = max(1, n // buckets)
        edges = [(k * size, (k + 1) * size if k < buckets - 1 else n) for k in range(buckets)]
        for r in live:
            trend[r[0]] = [
                (sum(1 for s in table[r][a:b] if s is not None) / (b - a)) if b > a else None
                for a, b in edges
            ]

    # Stalls: group by last live rung reached (ladder order).
    groups = collections.OrderedDict((r[0], []) for r in [("(none)",)] + live)
    for i, rec in enumerate(recs):
        last = None
        for r in live:
            if table[r][i] is not None:
                last = r
        groups["(none)" if last is None else last[0]].append(
            (rec, None if last is None else table[last][i])
        )
    stalls = []
    for label, members in groups.items():
        if not members:
            continue
        recs_g = [m[0] for m in members]
        after = [
            (m[0]["length"] - m[1]) if (m[1] is not None and m[0]["length"] is not None) else None
            for m in members
        ]
        beh = [r["behaviour"] for r in recs_g]
        stalls.append(
            {
                "last_rung": label,
                "episodes": len(members),
                "share": len(members) / n,
                "median_steps_after": _median(after),
                "truncation": collections.Counter(r["trunc"] for r in recs_g).most_common(3),
                "final_maps": collections.Counter(
                    f"{r['final_map'][0]}:{r['final_map'][1]}" for r in recs_g if r["final_map"]
                ).most_common(5),
                "final_cells": collections.Counter(
                    f"{r['final_map'][0]}:{r['final_map'][1]}@{r['final_cell'][0]},{r['final_cell'][1]}"
                    for r in recs_g
                    if r["final_map"] and r["final_cell"]
                ).most_common(3),
                "hp_end": _mean(b.get("hp_end") for b in beh),
                "lead_attack_pp_end": _mean(b.get("lead_attack_pp_end") for b in beh),
                "able_end": _mean(b.get("able_end") for b in beh),
                "in_battle_end": _mean(b.get("in_battle_end") for b in beh),
                "whiteouts": _mean(r["whiteouts"] for r in recs_g),
                "steps_since_new_map": _mean(
                    (
                        (r["length"] - b["last_new_map_step"])
                        if b.get("last_new_map_step") is not None and r["length"] is not None
                        else None
                    )
                    for r, b in zip(recs_g, beh)
                ),
                "top_level_end": _mean(b.get("max_level_end") for b in beh),
                "party_size_end": _mean(b.get("party_size_end") for b in beh),
            }
        )
    # Checkpoint fires behind the episode's start (unpaid; Rewards
    # checkpoint_story_rank): a high share means the policy still walks back
    # to skipped earlier beats.
    behind = collections.Counter()
    behind_eps = 0
    for r in recs:
        flags = {int(f) for f, _s in (r["behaviour"] or {}).get("behind_flag_fire_steps") or []}
        behind_eps += bool(flags)
        behind.update(flags)
    return {
        "n": n,
        "funnel": funnel,
        "trend": trend,
        "stalls": stalls,
        "behind_start": {
            "episodes": behind_eps,
            "share": behind_eps / n if n else None,
            "flags": behind.most_common(),
        },
    }


def _f(x, pct=False, nd=2):
    if x is None:
        return "-"
    if pct:
        return f"{100 * x:.0f}%"
    if isinstance(x, float):
        return f"{x:,.{nd}f}" if abs(x) < 1000 else f"{x:,.0f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def print_report(res, title):
    print(f"=== {title}: {res['n']} episodes ===\n")
    print("-- Funnel (story order) --")
    print(
        f"  {'rung':28s} {'status':9s} {'reach':>6s} {'conv':>6s} {'leg steps':>10s} {'med step':>9s}"
    )
    for row in res["funnel"]:
        print(
            f"  {row['rung'][:28]:28s} {row['status']:9s} {_f(row['reach_rate'], pct=True):>6s} "
            f"{_f(row.get('conversion'), pct=True):>6s} {_f(row.get('median_leg_steps'), nd=0):>10s} "
            f"{_f(row.get('median_step'), nd=0):>9s}"
        )
    if res["trend"]:
        print("\n-- Reach rate by episode bucket (oldest first) --")
        for label, rates in res["trend"].items():
            print(f"  {label[:28]:28s} " + "  ".join(f"{_f(r, pct=True):>4s}" for r in rates))
    bs = res.get("behind_start") or {}
    if bs.get("episodes"):
        print(
            f"\n-- Behind-start checkpoint fires (unpaid): {bs['episodes']} episodes "
            f"({_f(bs['share'], pct=True)}), flags {bs['flags']} --"
        )
    print("\n-- Stalls: episodes grouped by the last rung reached --")
    for s in res["stalls"]:
        print(
            f"\n  [{s['last_rung']}] {s['episodes']} episodes ({_f(s['share'], pct=True)}), "
            f"median {_f(s['median_steps_after'], nd=0)} steps after it"
        )
        print(f"    ended by: {s['truncation']}")
        print(f"    final maps: {s['final_maps']}")
        print(f"    final cells: {s['final_cells']}")
        print(
            f"    end state: hp {_f(s['hp_end'])}, lead attack PP {_f(s['lead_attack_pp_end'])}, "
            f"able {_f(s['able_end'])}, in battle {_f(s['in_battle_end'])}, "
            f"whiteouts {_f(s['whiteouts'])}, steps since new map {_f(s['steps_since_new_map'], nd=0)}, "
            f"top level {_f(s['top_level_end'], nd=1)}, party {_f(s['party_size_end'], nd=1)}"
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Story funnel and stall report from an info.pth.")
    ap.add_argument("info_path")
    ap.add_argument("--config", help="stage config whose probe goals define the ladder")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--seeded", action="store_true", help="seeded episodes only")
    group.add_argument("--all", action="store_true", help="honest and seeded together")
    ap.add_argument("--buckets", type=int, default=4)
    ap.add_argument("--last", type=int, default=0, help="only the last N selected episodes")
    ap.add_argument("--json", help="write the result as JSON")
    args = ap.parse_args(argv)

    info = torch.load(args.info_path, map_location="cpu", weights_only=False)
    ladder = ladder_from_config(args.config) if args.config else DEFAULT_LADDER
    recs = episode_records(info)
    if args.seeded:
        recs, title = [r for r in recs if r["seeded"]], "Seeded episodes"
    elif args.all:
        title = "All episodes"
    else:
        recs, title = [r for r in recs if not r["seeded"]], "Honest episodes"
    if args.last:
        recs = recs[-args.last :]
        title += f" (last {args.last})"
    res = analyse(recs, ladder, buckets=args.buckets)
    print_report(res, title)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
