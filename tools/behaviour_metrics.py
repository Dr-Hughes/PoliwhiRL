# -*- coding: utf-8 -*-
"""Behaviour metrics: what the agent did each episode, not what it was paid.

Builds one row per episode from a checkpoint's ``info.pth``, joining:

* the per-episode series the agent has always kept (coverage, flags,
  catches, whiteouts, heals, wall bumps, level gains, ...);
* the battle ledger (``episode_battles``: per-battle outcomes);
* the behaviour tracker (``episode_behaviour``: experience, faints,
  switches, balls, items, money, time split, first-occurrence steps), for
  runs that have it;
* the reward sources (``reward_<source>``), so behaviour and payment can be
  read side by side.

Then prints every metric, grouped by category, as honest-episode means over
equal episode buckets (oldest first) plus the last-100 mean, and optionally
writes the full table (``--csv``, ``--json``) for long-term analysis across
runs. Every metric's definition is in docs/operations/behaviour-metrics.md.

Series shorter than the episode count (a run resumed from a checkpoint that
predates them) are aligned from the end, and the missing early rows are
blank, never zero.

    uv run python tools/behaviour_metrics.py \\
        "Training Outputs/pre_falkner_v8/Checkpoints/info.pth" \\
        --buckets 8 --csv "Training Outputs/_analysis/v8/behaviour.csv"
"""

import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Plain per-episode series copied as they are: (column, episode_data key).
_SERIES = (
    ("reward", "episode_rewards"),
    ("steps", "episode_lengths"),
    ("unique_maps", "episode_unique_maps"),
    ("unique_cells", "episode_unique_cells"),
    ("flag_fires", "episode_flag_fires"),
    ("archive_size", "episode_archive_size"),
    ("frontier_new_cells", "episode_frontier_new_cells"),
    ("frontier_revisit_cells", "episode_frontier_revisit_cells"),
    ("catches", "episode_catches"),
    ("new_species_catches", "episode_new_species_catches"),
    ("duplicate_catches", "episode_duplicate_catches"),
    ("pokedex_seen", "episode_pokedex_seen"),
    ("pokedex_owned", "episode_pokedex_owned"),
    ("trainer_wins", "episode_trainer_wins"),
    ("npc_talks", "episode_npc_talks"),
    ("whiteouts", "episode_whiteouts"),
    ("pokecenter_heals", "episode_heals"),
    ("wall_bumps", "episode_wall_bumps"),
    ("walk_presses", "episode_walk_presses"),
    ("lead_level_gains", "episode_lead_level_gains"),
    ("nonlead_level_gains", "episode_nonlead_level_gains"),
    ("final_stagnation_clock", "episode_final_stagnation_clock"),
    ("step_frames", "episode_step_frames"),
    ("goal_success", "episode_goal_success"),
)

# Metric catalogue for the printed summary: (category, [columns]). Columns
# absent from a run are skipped; columns not listed still go to --csv.
CATALOGUE = (
    (
        "Exploration",
        [
            "unique_maps",
            "unique_cells",
            "frontier_new_cells",
            "frontier_revisit_cells",
            "map_changes",
            "archive_size",
            "wall_bump_rate",
        ],
    ),
    (
        "Story",
        ["flag_fires", "deepest_flag_step", "trainer_rungs_fired", "npc_talks", "goal_success"],
    ),
    (
        "Party & levelling",
        [
            "exp_gained",
            "exp_per_1k_steps",
            "level_ups",
            "lead_level_gains",
            "nonlead_level_gains",
            "top1_level",
            "top2_level",
            "top3_level",
            "sum_levels_end",
            "party_size_end",
            "party_size_max",
            "party_joins",
            "party_leaves",
            "evolutions",
        ],
    ),
    (
        "Catching",
        [
            "catches",
            "new_species_catches",
            "duplicate_catches",
            "pokedex_seen",
            "pokedex_owned",
            "balls_thrown",
            "catch_per_ball",
            "balls_end",
        ],
    ),
    (
        "Battles",
        [
            "battles",
            "wild_battles",
            "trainer_battles",
            "wild_ko",
            "wild_fled",
            "wild_caught",
            "wild_flee_rate",
            "wild_ko_rate",
            "trainer_won",
            "trainer_lost",
            "trainer_win_rate",
            "trainer_wins",
            "battle_whiteouts",
            "mean_battle_steps",
            "trainer_hp_in",
            "battle_time_share",
            "switches_voluntary",
            "switches_forced",
            "faints",
            "se_move_available_steps",
        ],
    ),
    (
        "Survival & healing",
        [
            "whiteouts",
            "pokecenter_heals",
            "heal_items_used",
            "heal_items_used_in_battle",
            "heal_items_end",
            "low_hp_overworld_steps",
            "low_hp_share",
            "min_party_hp_frac",
        ],
    ),
    (
        "Money & items",
        [
            "money_end",
            "money_gained",
            "money_spent",
            "money_lost_whiteout",
            "mart_visits",
            "mart_steps",
            "mart_menu_steps",
            "key_items_end",
        ],
    ),
    (
        "Time use",
        [
            "steps",
            "overworld_steps",
            "battle_steps",
            "script_steps",
            "menu_steps",
            "walk_presses",
            "final_stagnation_clock",
        ],
    ),
    (
        "End state",
        [
            "hp_end",
            "pp_end",
            "lead_attack_pp_end",
            "able_end",
            "in_battle_end",
            "maps_entered",
            "last_new_map_step",
            "steps_since_new_map",
        ],
    ),
    (
        "First occurrence (step; -1 = never)",
        [
            "first_battle_step",
            "first_trainer_battle_step",
            "first_level_up_step",
            "first_catch_step",
            "first_faint_step",
            "first_whiteout_step",
            "first_heal_step",
            "first_party_grew_step",
            "first_evolution_step",
            "first_switch_step",
            "first_ball_thrown_step",
            "first_heal_item_used_step",
            "first_money_spent_step",
            "first_mart_visit_step",
        ],
    ),
)


def _aligned(series, n):
    """Series aligned to the last ``n`` episodes, padded with None at the
    front when it is shorter (a run resumed from an older checkpoint)."""
    series = list(series or [])
    if len(series) >= n:
        return series[len(series) - n :]
    return [None] * (n - len(series)) + series


def _num(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _ratio(a, b):
    if a is None or b is None or not b:
        return None
    return a / b


def _battle_columns(battles):
    """Columns derived from one episode's ledger records."""
    wild = [b for b in battles if int(b.get("type", 0)) == 1]
    trainer = [b for b in battles if int(b.get("type", 0)) not in (0, 1)]
    out = {
        "battles": len(battles),
        "wild_battles": len(wild),
        "trainer_battles": len(trainer),
        "wild_ko": sum(b["outcome"] == "ko" for b in wild),
        "wild_fled": sum(b["outcome"] == "ended" for b in wild),
        "wild_caught": sum(b["outcome"] == "caught" for b in wild),
        "trainer_won": sum(b["outcome"] == "won" for b in trainer),
        "trainer_lost": sum(b["outcome"] == "whiteout" for b in trainer),
        "battle_whiteouts": sum(b["outcome"] == "whiteout" for b in battles),
        "mean_battle_steps": (
            sum(int(b.get("steps", 0)) for b in battles) / len(battles) if battles else None
        ),
        "trainer_hp_in": (
            sum(float(b.get("hp_start", 0.0)) for b in trainer) / len(trainer) if trainer else None
        ),
    }
    finished_wild = [b for b in wild if b["outcome"] != "cut"]
    out["wild_flee_rate"] = _ratio(out["wild_fled"], len(finished_wild))
    out["wild_ko_rate"] = _ratio(out["wild_ko"], len(finished_wild))
    finished_tr = [b for b in trainer if b["outcome"] != "cut"]
    out["trainer_win_rate"] = _ratio(out["trainer_won"], len(finished_tr))
    return out


def build_rows(info):
    """One dict per episode: every metric this run can supply."""
    ed = info.get("episode_data", info)
    seeded = list(ed.get("episode_seeded") or [])
    n = len(seeded)
    rows = [{"episode": i, "seeded": bool(seeded[i])} for i in range(n)]

    for col, key in _SERIES:
        if key not in ed:
            continue
        for row, v in zip(rows, _aligned(ed[key], n)):
            row[col] = _num(v)

    if "episode_truncation_cause" in ed:
        for row, v in zip(rows, _aligned(ed["episode_truncation_cause"], n)):
            row["truncation_cause"] = v
    if "episode_final_map" in ed:
        for row, v in zip(rows, _aligned(ed["episode_final_map"], n)):
            row["final_map"] = f"{v[0]}:{v[1]}" if v else None

    if "episode_flag_fire_steps" in ed:
        for row, fires in zip(rows, _aligned(ed["episode_flag_fire_steps"], n)):
            if fires is None:
                continue
            row["deepest_flag"] = fires[-1][0] if fires else None
            row["deepest_flag_step"] = float(fires[-1][1]) if fires else None
    if "episode_milestone_fire_steps" in ed:
        for row, fires in zip(rows, _aligned(ed["episode_milestone_fire_steps"], n)):
            if fires is not None:
                row["trainer_rungs_fired"] = float(len(fires))

    if "episode_top3_levels" in ed:
        for row, top in zip(rows, _aligned(ed["episode_top3_levels"], n)):
            if top is None:
                continue
            for k in range(3):
                row[f"top{k + 1}_level"] = float(top[k]) if len(top) > k else 0.0

    if "episode_battles" in ed:
        for row, battles in zip(rows, _aligned(ed["episode_battles"], n)):
            if battles is not None:
                row.update(_battle_columns(battles))

    if "episode_behaviour" in ed:
        for row, beh in zip(rows, _aligned(ed["episode_behaviour"], n)):
            if not beh:
                continue
            for k, v in beh.items():
                if k == "steps":
                    continue  # episode_lengths is the canonical step count
                if isinstance(v, (dict, list, tuple)):
                    continue  # map_first_steps: read by tools/funnel_report.py
                row[k] = _num(v)

    if "episode_reward_sources" in ed:
        for row, src in zip(rows, _aligned(ed["episode_reward_sources"], n)):
            for k, v in (src or {}).items():
                row[f"reward_{k}"] = _num(v)

    for row in rows:
        steps = row.get("steps")
        row["wall_bump_rate"] = _ratio(row.get("wall_bumps"), row.get("walk_presses"))
        if row.get("exp_gained") is not None and steps:
            row["exp_per_1k_steps"] = 1000.0 * row["exp_gained"] / steps
        row["catch_per_ball"] = _ratio(row.get("catches"), row.get("balls_thrown"))
        if row.get("last_new_map_step") is not None and steps:
            row["steps_since_new_map"] = steps - row["last_new_map_step"]
        if row.get("battle_steps") is not None and steps:
            row["battle_time_share"] = row["battle_steps"] / steps
        if row.get("low_hp_overworld_steps") is not None and row.get("overworld_steps"):
            row["low_hp_share"] = row["low_hp_overworld_steps"] / row["overworld_steps"]
    return rows


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def bucket_means(rows, col, buckets):
    """Means of ``col`` over ``buckets`` equal slices of ``rows`` (oldest
    first); None for a slice with no value."""
    n = len(rows)
    if not n:
        return []
    out = []
    for b in range(buckets):
        lo, hi = b * n // buckets, (b + 1) * n // buckets
        out.append(_mean([r.get(col) for r in rows[lo:hi]]) if hi > lo else None)
    return out


def _first_means(rows, col):
    """For a first_*_step column: share of episodes where it happened, and
    the mean step among those."""
    vals = [r.get(col) for r in rows if r.get(col) is not None]
    hit = [v for v in vals if v >= 0]
    return (len(hit) / len(vals) if vals else None), _mean(hit)


def _fmt(v):
    if v is None:
        return "-"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}"


def print_summary(rows, buckets, label):
    print(f"=== {label}: {len(rows)} episodes, {buckets} buckets oldest first, then last-100 ===")
    if not rows:
        print("  (no episodes)")
        return
    tail = rows[-100:]
    for category, cols in CATALOGUE:
        present = [c for c in cols if any(r.get(c) is not None for r in rows)]
        if not present:
            continue
        print(f"\n-- {category} --")
        for col in present:
            if col.startswith("first_") and col.endswith("_step"):
                share, mean_step = _first_means(rows, col)
                t_share, t_step = _first_means(tail, col)
                print(
                    f"  {col:28s} happened {_fmt(share)} (last-100 {_fmt(t_share)}),"
                    f" mean step {_fmt(mean_step)} (last-100 {_fmt(t_step)})"
                )
                continue
            means = bucket_means(rows, col, buckets)
            print(
                f"  {col:28s} [{', '.join(_fmt(m) for m in means)}]"
                f"  last-100 {_fmt(_mean([r.get(col) for r in tail]))}"
            )
    sources = sorted({k for r in rows for k in r if k.startswith("reward_")})
    if sources:
        print("\n-- Reward sources (for side-by-side reading) --")
        for col in sources:
            means = bucket_means(rows, col, buckets)
            print(f"  {col:28s} [{', '.join(_fmt(m) for m in means)}]")
    if not any("exp_gained" in r for r in rows):
        print(
            "\n  (no episode_behaviour in this run: experience, faints, switches, items, money"
            " and time-split metrics need a run with behaviour_tracker.py)"
        )


def write_csv(rows, path):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-episode behaviour metrics from an info.pth.")
    ap.add_argument("info_path", help="a checkpoint's info.pth")
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--seeded", action="store_true", help="also summarise seeded episodes")
    ap.add_argument("--csv", help="write every episode row (all columns) here")
    ap.add_argument("--json", help="write every episode row here as a JSON list")
    args = ap.parse_args(argv)

    import torch

    info = torch.load(args.info_path, map_location="cpu", weights_only=False)
    rows = build_rows(info)
    print_summary([r for r in rows if not r["seeded"]], args.buckets, "Honest episodes")
    if args.seeded:
        print()
        print_summary([r for r in rows if r["seeded"]], args.buckets, "Seeded episodes")
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nwrote {len(rows)} rows -> {args.csv}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(rows, fh)
        print(f"wrote {len(rows)} rows -> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
