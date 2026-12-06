# -*- coding: utf-8 -*-
"""Per-episode behaviour counters for long-term analysis.

Rewards say what was paid. These counters say what the agent *did*: how
much experience it earned, how often its Pokémon fainted, whether it
switched, threw balls, used items, spent money, healed, and how its time
split between walking, battle, scripts and menus. Fed one valid frame at a
time by ``Rewards.calculate_reward`` (beside the battle ledger) and never
read by the reward path. Exported per episode through
``Rewards.get_episode_event_counts()["behaviour"]`` and stored by the agent
as ``episode_data["episode_behaviour"]`` (one flat dict per episode, so a new
counter needs no agent change). ``tools/behaviour_metrics.py`` turns it, and
the older per-episode series, into a table; definitions are in
``docs/operations/behaviour-metrics.md``.

Every counter is a plain int or float, except ``map_first_steps``: a dict
{"bank:num": step of first entry} used by ``tools/funnel_report.py`` to place
each episode on the story ladder and find where it stalled. "first_*_step"
counters are -1 when the event did not happen.
"""

from PoliwhiRL.environment.RAM import BATTLE_MOVE_FIELDS, EGG_SPECIES, PARTY_SLOT_FIELDS

_FIRSTS = (
    "battle",
    "trainer_battle",
    "level_up",
    "catch",
    "faint",
    "whiteout",
    "heal",
    "party_grew",
    "evolution",
    "money_spent",
    "ball_thrown",
    "heal_item_used",
    "switch",
    "mart_visit",
)

# Shop maps (map_bank, map_num), from tools/rom_maps/output/index.csv: every
# *_MART and the department-store sales floors (elevators and roofs left
# out). Diagnostics only: whether the agent walks into a shop and opens the
# clerk's menu, beside money_spent which says whether it buys.
SHOP_MAPS = frozenset(
    {
        (1, 8),
        (3, 48),
        (3, 55),
        (4, 6),
        (5, 5),
        (7, 7),
        (8, 3),
        (10, 6),
        (11, 11),
        (11, 12),
        (11, 13),
        (11, 14),
        (11, 15),
        (11, 16),
        (12, 9),
        (14, 5),
        (17, 6),
        (18, 10),
        (21, 5),
        (21, 6),
        (21, 7),
        (21, 8),
        (21, 9),
        (21, 10),
        (23, 8),
        (25, 5),
        (26, 4),
    }
)

LOW_HP_FRACTION = 0.25


class BehaviourTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.c = {
            # time split
            "steps": 0,
            "overworld_steps": 0,
            "battle_steps": 0,
            "wild_battle_steps": 0,
            "trainer_battle_steps": 0,
            "script_steps": 0,
            "menu_steps": 0,
            "low_hp_overworld_steps": 0,
            "map_changes": 0,
            "mart_visits": 0,
            "mart_steps": 0,
            "mart_menu_steps": 0,
            # party and progression
            "exp_gained": 0,
            "level_ups": 0,
            "evolutions": 0,
            "faints": 0,
            "party_size_start": -1,
            "party_size_end": 0,
            "party_size_max": 0,
            "party_joins": 0,
            "party_leaves": 0,
            "max_level_end": 0,
            "sum_levels_end": 0,
            "min_party_hp_frac": 1.0,
            "pokedex_seen_start": -1,
            "pokedex_seen_end": 0,
            "pokedex_owned_start": -1,
            "pokedex_owned_end": 0,
            "badges_start": -1,
            "badges_end": 0,
            "key_items_start": -1,
            "key_items_end": 0,
            # battle decisions
            "battles_wild": 0,
            "battles_trainer": 0,
            "switches_voluntary": 0,
            "switches_forced": 0,
            "balls_thrown": 0,
            "heal_items_used": 0,
            "heal_items_used_in_battle": 0,
            "se_move_available_steps": 0,
            # resources
            "money_start": -1,
            "money_end": 0,
            "money_gained": 0,
            "money_spent": 0,
            "money_lost_whiteout": 0,
            "balls_start": -1,
            "balls_end": 0,
            "heal_items_start": -1,
            "heal_items_end": 0,
            # end state and stall timing (where and how an episode stopped)
            "hp_end": 0.0,
            "pp_end": 0.0,
            "lead_attack_pp_end": 0.0,
            "able_end": 0.0,
            "in_battle_end": 0,
            "last_new_map_step": 0,
            "maps_entered": 0,
            "map_first_steps": {},
        }
        for k in _FIRSTS:
            self.c[f"first_{k}_step"] = -1
        self._prev = None

    def _first(self, key):
        k = f"first_{key}_step"
        if self.c[k] < 0:
            self.c[k] = self.c["steps"]

    def observe(self, env_vars, *, whiteout=False, catches=0, heals=0):
        """Feed one valid frame. ``whiteout`` is this frame's whiteout flag;
        ``catches`` and ``heals`` are the episode's running counts so far."""
        c = self.c
        c["steps"] += 1
        bt = int(env_vars.get("battle_type", 0))
        party_size, _lvl, _hp, exp = env_vars["party_info"]
        party_size = int(party_size)
        money = int(env_vars.get("money", 0))
        balls = int(env_vars.get("pokeball_count", 0))
        heal_items = int(env_vars.get("heal_item_count", 0))
        species = tuple(env_vars.get("party_species") or ())
        levels = tuple(env_vars.get("party_levels") or ())
        res = env_vars.get("party_resources") or (0.0,) * 5
        block = env_vars.get("battle_block")
        map_key = (int(env_vars.get("map_bank", 0)), int(env_vars.get("map_num", 0)))
        menu = env_vars.get("menu_state") or (0,)
        script = bool(env_vars.get("script_active", False))

        # Starting values (first frame of the episode).
        for key, val in (
            ("party_size", party_size),
            ("money", money),
            ("balls", balls),
            ("heal_items", heal_items),
            ("pokedex_seen", int(env_vars.get("pokedex_seen", 0))),
            ("pokedex_owned", int(env_vars.get("pokedex_owned", 0))),
            ("badges", bin(int(env_vars.get("johto_badges", 0))).count("1")),
            ("key_items", int(env_vars.get("key_items_count", 0))),
        ):
            if c[f"{key}_start"] < 0:
                c[f"{key}_start"] = val
            c[f"{key}_end"] = val
        c["party_size_max"] = max(c["party_size_max"], party_size)
        if levels:
            c["max_level_end"] = max(levels)
            c["sum_levels_end"] = sum(levels)

        mk = f"{map_key[0]}:{map_key[1]}"
        if mk not in c["map_first_steps"]:
            c["map_first_steps"][mk] = c["steps"]
            c["maps_entered"] += 1
            c["last_new_map_step"] = c["steps"]

        # party_resources is (hp, pp, lead hp, lead attack pp, able); read
        # defensively so a shorter tuple can never crash an env worker.
        def _res(i):
            return float(res[i]) if len(res) > i else 0.0

        c["hp_end"] = _res(0)
        c["pp_end"] = _res(1)
        c["lead_attack_pp_end"] = _res(3)
        c["able_end"] = _res(4)
        c["in_battle_end"] = int(bool(bt))

        in_shop = map_key in SHOP_MAPS
        if in_shop:
            c["mart_steps"] += 1
            if menu and float(menu[0]) > 0:
                c["mart_menu_steps"] += 1

        # Time split.
        if bt:
            c["battle_steps"] += 1
            c["wild_battle_steps" if bt == 1 else "trainer_battle_steps"] += 1
        elif script:
            c["script_steps"] += 1
        elif menu and float(menu[0]) > 0:
            c["menu_steps"] += 1
        else:
            c["overworld_steps"] += 1
            if party_size and float(res[0]) < LOW_HP_FRACTION:
                c["low_hp_overworld_steps"] += 1
        if party_size:
            c["min_party_hp_frac"] = min(c["min_party_hp_frac"], float(res[0]))

        active, fainted, best_eff = self._battle_slots(block)
        if bt and best_eff > 0:
            c["se_move_available_steps"] += 1

        p = self._prev
        if p is not None:
            if map_key != p["map"]:
                c["map_changes"] += 1
                if in_shop:
                    c["mart_visits"] += 1
                    self._first("mart_visit")
            if bt and not p["bt"]:
                c["battles_wild" if bt == 1 else "battles_trainer"] += 1
                self._first("battle")
                if bt != 1:
                    self._first("trainer_battle")
            same_party = party_size == p["party_size"] and party_size > 0
            if same_party and exp > p["exp"]:
                c["exp_gained"] += int(exp - p["exp"])
            if same_party and len(levels) == len(p["levels"]):
                deltas = [a - b for a, b in zip(levels, p["levels"])]
                if deltas and min(deltas) >= 0 and sum(deltas) > 0:
                    c["level_ups"] += sum(deltas)
                    self._first("level_up")
            if same_party and levels == p["levels"] and len(species) == len(p["species"]):
                # One slot's species changed with every level unchanged: an
                # evolution (a reorder permutes levels too; an egg hatching
                # changes from EGG_SPECIES and is not counted).
                changed = [i for i, (a, b) in enumerate(zip(species, p["species"])) if a != b]
                if len(changed) == 1 and p["species"][changed[0]] != EGG_SPECIES:
                    c["evolutions"] += 1
                    self._first("evolution")
            if party_size > p["party_size"]:
                c["party_joins"] += party_size - p["party_size"]
                self._first("party_grew")
            elif party_size < p["party_size"]:
                c["party_leaves"] += p["party_size"] - party_size
            if same_party and fainted is not None and p["fainted"] is not None:
                new_faints = sum(1 for a, b in zip(fainted, p["fainted"]) if a and not b)
                if new_faints:
                    c["faints"] += new_faints
                    self._first("faint")
            # Switches: the active slot changes inside one battle.
            if bt and p["bt"] and active is not None and p["active"] is not None:
                if active != p["active"]:
                    prev_fainted = p["fainted"] is not None and p["fainted"][p["active"]]
                    c["switches_forced" if prev_fainted else "switches_voluntary"] += 1
                    if not prev_fainted:
                        self._first("switch")
            # Money: a whiteout halves it; anything else down is spending.
            dm = money - p["money"]
            if dm > 0:
                c["money_gained"] += dm
            elif dm < 0:
                if whiteout or p["whiteout"]:
                    c["money_lost_whiteout"] += -dm
                else:
                    c["money_spent"] += -dm
                    self._first("money_spent")
            if balls < p["balls"]:
                if bt:
                    c["balls_thrown"] += p["balls"] - balls
                    self._first("ball_thrown")
            if heal_items < p["heal_items"]:
                c["heal_items_used"] += p["heal_items"] - heal_items
                if bt or p["bt"]:
                    c["heal_items_used_in_battle"] += p["heal_items"] - heal_items
                self._first("heal_item_used")
            if catches > p["catches"]:
                self._first("catch")
            if heals > p["heals"]:
                self._first("heal")
        if whiteout:
            self._first("whiteout")
        c["party_size_end"] = party_size
        self._prev = {
            "map": map_key,
            "bt": bt,
            "party_size": party_size,
            "exp": exp,
            "levels": levels,
            "species": species,
            "fainted": fainted,
            "active": active,
            "money": money,
            "balls": balls,
            "heal_items": heal_items,
            "catches": catches,
            "heals": heals,
            "whiteout": whiteout,
        }

    @staticmethod
    def _battle_slots(block):
        """(active slot index or None, per-slot fainted tuple or None, best
        effectiveness feature of the active slot) from RAM.get_battle_block."""
        if not block:
            return None, None, 0.0
        nm, npf = 4 * len(BATTLE_MOVE_FIELDS), len(PARTY_SLOT_FIELDS)
        i_f = PARTY_SLOT_FIELDS.index("fainted")
        i_a = PARTY_SLOT_FIELDS.index("active")
        i_p = PARTY_SLOT_FIELDS.index("present")
        i_b = PARTY_SLOT_FIELDS.index("best_effect")
        slots = [block[nm + i * npf : nm + (i + 1) * npf] for i in range(6)]
        fainted = tuple(bool(s[i_f]) for s in slots if s[i_p])
        present = [s for s in slots if s[i_p]]
        active = next((k for k, s in enumerate(present) if s[i_a]), None)
        best = float(present[active][i_b]) if active is not None else 0.0
        return active, fainted, best

    def export(self):
        out = dict(self.c)
        out["map_first_steps"] = dict(self.c["map_first_steps"])
        return out
