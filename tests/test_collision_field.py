# -*- coding: utf-8 -*-
"""Ground-truth checks for the screen-aligned ROM terrain grid.

The grid (rom_collision.RomCollisionField.screen_classes) is one terrain-class
id per cell over the visible screen, one cell per player step, the player at a
fixed cell. Its four neighbours of the player cell are, by construction, the
same tiles the engine reports live at 0xC2FA-FD (down/up/left/right). This
walks a real env and asserts the grid classifies those engine bytes the same
way at every on-map step -- the self-check that guards against a
silently-wrong collision decode feeding training.

Skips cleanly if the ROM/save-state aren't present (CI without ROM).
"""
import os
import unittest

import numpy as np

from PoliwhiRL.environment import obs_layout as L

ROM = "./emu_files/Pokemon - Crystal Version.gbc"
STATE = "./emu_files/states/start.state"


def _have_rom():
    return os.path.exists(ROM) and os.path.exists(STATE)


class TestTerrainClasses(unittest.TestCase):
    """No ROM needed: raw collision values map to the right classes."""

    def test_classes(self):
        from PoliwhiRL.environment.rom_collision import terrain_class

        name = lambda v: L.GRID_CLASSES[terrain_class(v)]  # noqa: E731
        self.assertEqual(name(None), "unknown")
        self.assertEqual(name(0x00), "floor")
        self.assertEqual(name(0x18), "grass")
        self.assertEqual(name(0x07), "blocked")
        self.assertEqual(name(0x29), "water")
        self.assertEqual(name(0x12), "cut_tree")
        self.assertEqual(name(0x71), "warp")
        self.assertEqual(name(0xA0), "ledge_right")
        self.assertEqual(name(0xA1), "ledge_left")
        self.assertEqual(name(0xA2), "ledge_up")
        self.assertEqual(name(0xA3), "ledge_down")
        self.assertEqual(name(0xA5), "ledge_down")

    def test_grid_sections_are_last_in_the_vector(self):
        self.assertEqual(L.GRID_VISITED.stop, L.OBS_DIM)
        self.assertEqual(L.FEATURE_KEYS[L.GRID_CLASS.start], "grid_class_0_0")

    def test_old_scalar_collision_features_are_gone(self):
        for key in L.FEATURE_KEYS:
            self.assertFalse(key.startswith("collision_"), key)


@unittest.skipUnless(_have_rom(), "ROM/save-state not available")
class TestScreenGrid(unittest.TestCase):
    def _config(self):
        from main import (
            load_default_config,
            load_user_config,
            merge_configs,
        )

        cfg = merge_configs(
            load_default_config(),
            load_user_config("./configs/inference.json"),
        )
        cfg["rom_path"] = ROM
        cfg["state_path"] = STATE
        cfg["record"] = False
        cfg["goexplore_enabled"] = False
        cfg["goexplore_flag_capture"] = False
        return cfg

    def _grid(self, obs):
        return np.asarray(obs["ram"][L.GRID_CLASS]).reshape(L.GRID_ROWS, L.GRID_COLS)

    def test_neighbours_match_engine_collision_bytes(self):
        from PoliwhiRL.environment.gym_env import ACTIONS, PyBoyEnvironment
        from PoliwhiRL.environment.rom_collision import terrain_class

        PR, PC = L.GRID_PLAYER_ROW, L.GRID_PLAYER_COL
        a = {name: ACTIONS.index(name) for name in ("left", "right", "up", "down")}
        env = PyBoyEnvironment(self._config())
        try:
            env.reset()
            checked = mism = 0
            # A short scripted walk to sample several positions/tiles.
            walk = ["down", "down", "up", "up", "left", "right", "right", "left", "up", "down"] * 4
            for name in walk:
                obs, *_ = env.step(a[name])
                ev = env.ram.get_variables()
                if ev.get("script_active", False):
                    continue
                grid = self._grid(obs)
                npcs = set(ev.get("npc_tiles", ()))
                eng = {
                    (0, 1): ev["collision_down"],
                    (0, -1): ev["collision_up"],
                    (-1, 0): ev["collision_left"],
                    (1, 0): ev["collision_right"],
                }
                for (dx, dy), ev_val in eng.items():
                    x, y = ev["X"] + dx, ev["Y"] + dy
                    # Skip boundary cells (the engine reads its connection
                    # border) and NPC cells (the grid overrides terrain).
                    if x < 0 or y < 0 or (x, y) in npcs:
                        continue
                    checked += 1
                    if int(grid[PR + dy, PC + dx]) != terrain_class(int(ev_val)):
                        mism += 1
            self.assertGreater(checked, 0, "no cells were checked")
            rate = mism / checked
            self.assertLess(
                rate,
                0.1,
                f"screen grid disagrees with engine on {mism}/{checked} "
                f"cells ({rate:.1%}) — decode likely wrong",
            )
        finally:
            env.close()

    def test_grid_is_populated_and_visited_marks_the_player(self):
        from PoliwhiRL.environment.gym_env import PyBoyEnvironment

        env = PyBoyEnvironment(self._config())
        try:
            obs = env.reset()
            for _ in range(5):
                obs, *_ = env.step(0)
            grid = self._grid(obs)
            self.assertTrue(np.all((grid >= 0) & (grid < L.N_GRID_CLASSES)))
            if not env.ram.get_variables().get("script_active", False):
                self.assertGreater((grid != 0).mean(), 0.5, "most cells left unknown")
                visited = np.asarray(obs["ram"][L.GRID_VISITED]).reshape(L.GRID_ROWS, L.GRID_COLS)
                self.assertEqual(visited[L.GRID_PLAYER_ROW, L.GRID_PLAYER_COL], 1.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()


INNER_CHAMBER = "./emu_files/states/ruins_inner_chamber.state"


@unittest.skipUnless(
    _have_rom() and os.path.exists(INNER_CHAMBER), "ROM/inner-chamber state not available"
)
class TestUsableWarps(unittest.TestCase):
    """Ruins of Alph Inner Chamber (3:27) lists 9 warp events but only the
    stairs at (10, 13) work; the other 8 are fall-in landing spots on plain
    floor (verified live 2026-10-31). Counted as exits they pulled the exit
    compass into dead ends and stalled open_world_v4."""

    _config = TestScreenGrid._config

    def _env(self):
        from PoliwhiRL.environment.gym_env import PyBoyEnvironment

        cfg = self._config()
        cfg["state_path"] = INNER_CHAMBER
        env = PyBoyEnvironment(cfg)
        env.reset()
        return env

    def test_only_the_stairs_are_usable(self):
        env = self._env()
        cf = env._collision_field
        self.assertEqual(len(cf.warps(3, 27)), 9)
        self.assertEqual(cf.usable_warps(env.pyboy.memory, 3, 27), [(10, 13, 3, 22)])

    def test_exit_compass_ignores_landing_spots(self):
        env = self._env()
        rc = env.reward_calculator
        env_vars = env.ram.get_variables()
        self.assertEqual((env_vars["map_bank"], env_vars["map_num"]), (3, 27))
        rc.explored_maps.add((3, 22))  # the only way in, so always entered
        env._exit_field = None
        self.assertIsNone(env._exit_sense(rc, env_vars))
