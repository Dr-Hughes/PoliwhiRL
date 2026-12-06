# -*- coding: utf-8 -*-
"""Per-battle diagnostic records (v8 plan, M1).

One record per battle: where it started, against what, the party's state on
the way in and out, and how it ended. Fed one valid frame at a time by
``Rewards.calculate_reward``; never read by the reward path. Exported per
episode through ``Rewards.get_episode_event_counts()["battles"]`` and stored
by the agent as ``episode_data["episode_battles"]``.

Outcome rules, applied on the first frame with ``battle_type == 0`` after a
battle (or at episode end for a battle still open):

* ``whiteout`` — the party's total HP was 0 on the last battle frame or on
  the exit frame (every loss ends that way; the warp home comes later).
* ``caught``   — the catch counter rose during the battle.
* ``won``      — a trainer battle that ended with the party standing (trainer
  battles cannot be fled).
* ``ko``       — a wild battle whose enemy fainted.
* ``ended``    — anything else: fled, or the wild Pokémon ran.
* ``cut``      — the episode ended while the battle was still running.
"""

MAX_RECORDS_PER_EPISODE = 256


def _level_from_identity(identity):
    """Enemy level from RAM.get_battle_identity (level / 100 at index -2)."""
    if not identity or len(identity) < 2:
        return 0
    return int(round(float(identity[-2]) * 100))


class BattleLedger:
    def __init__(self, max_records=MAX_RECORDS_PER_EPISODE):
        self.max_records = int(max_records)
        self.reset()

    def reset(self):
        self.records = []
        self.dropped = 0
        self._open: dict | None = None
        self._catches_at_start = 0
        self._last_party_hp = None
        self._last_enemy_hp = None

    def observe(self, env_vars, catches_so_far):
        """Feed one valid frame. ``catches_so_far`` is the episode's running
        catch count (Rewards._episode_catches) after this frame."""
        bt = int(env_vars.get("battle_type", 0))
        party_hp = int(env_vars["party_info"][2])
        if bt != 0:
            if self._open is None:
                self._start(env_vars, bt, catches_so_far)
            self._update(env_vars, party_hp)
        elif self._open is not None:
            fainted = party_hp == 0 or self._last_party_hp == 0
            self._close(self._outcome(fainted, catches_so_far), env_vars)
        self._last_party_hp = party_hp

    def export(self):
        """The episode's records so far. A battle still running is included
        as ``cut`` without being closed, so calling this mid-episode (or more
        than once at the end) is safe."""
        out = [dict(r) for r in self.records]
        if self._open is not None and len(out) < self.max_records:
            out.append(dict(self._open, outcome="cut"))
        return out

    # ------------------------------------------------------------------ #

    def _start(self, env_vars, bt, catches_so_far):
        levels = tuple(env_vars.get("party_levels") or ())
        res = env_vars.get("party_resources") or (0.0, 0.0, 0.0, 0.0, 0.0)
        self._open = {
            "map": [int(env_vars["map_bank"]), int(env_vars["map_num"])],
            "type": bt,
            "trainer_class": int(env_vars.get("other_trainer_class", 0)) if bt == 2 else 0,
            "enemy_level": _level_from_identity(env_vars.get("battle_identity")),
            "lead_level": int(levels[0]) if levels else 0,
            "top_level": int(max(levels)) if levels else 0,
            "hp_start": round(float(res[0]), 3),
            "able_start": round(float(res[4]), 3),
            "hp_end": None,
            "ko": 0,
            "outcome": None,
            "steps": 0,
        }
        self._catches_at_start = int(catches_so_far)
        self._last_enemy_hp = None

    def _update(self, env_vars, party_hp):
        rec = self._open
        assert rec is not None
        rec["steps"] += 1
        # The enemy struct and trainer class can land a frame or two after
        # battle_type flips; take the first non-zero reading.
        if rec["type"] == 2 and not rec["trainer_class"]:
            rec["trainer_class"] = int(env_vars.get("other_trainer_class", 0))
        if not rec["enemy_level"]:
            rec["enemy_level"] = _level_from_identity(env_vars.get("battle_identity"))
        enemy_hp = int(env_vars.get("enemy_hp", 0))
        if self._last_enemy_hp is not None and self._last_enemy_hp > 0 and enemy_hp == 0:
            rec["ko"] += 1
        self._last_enemy_hp = enemy_hp
        res = env_vars.get("party_resources")
        if res:
            rec["hp_end"] = round(float(res[0]), 3)

    def _outcome(self, fainted, catches_so_far):
        rec = self._open
        assert rec is not None
        if fainted:
            return "whiteout"
        if int(catches_so_far) > self._catches_at_start:
            return "caught"
        if rec["type"] == 2:
            return "won"
        if self._last_enemy_hp == 0 and rec["ko"] > 0:
            return "ko"
        return "ended"

    def _close(self, outcome, env_vars):
        rec = self._open
        assert rec is not None
        rec["outcome"] = outcome
        if env_vars is not None:
            res = env_vars.get("party_resources")
            if res:
                rec["hp_end"] = round(float(res[0]), 3)
        if len(self.records) < self.max_records:
            self.records.append(rec)
        else:
            self.dropped += 1
        self._open = None
        self._last_enemy_hp = None
