# -*- coding: utf-8 -*-
"""Process-based vectorised wrapper around PyBoyEnvironment.

Each worker process owns one PyBoyEnvironment instance with its own
per-instance temp directory (handled by the env itself). Workers auto-reset
on done so the main loop can collect fixed-length rollouts across N envs
without having to track episode boundaries inside the wrapper.

Uses the 'spawn' multiprocessing context for portability (macOS default,
also safer than 'fork' for libraries that initialise SDL/threads on import).
"""
import glob
import multiprocessing as mp
import os
import traceback
import numpy as np

from PoliwhiRL.environment.gym_env import PyBoyEnvironment


_TRAJECTORY_MARKER = "# trajectory"


def _load_actions_file(path):
    """Read a `.steps` file and return a list of trajectories.

    Supports two formats in the same file:
      (a) Single-trajectory: just one int per line, optional `#` comments
          and blank lines. The whole file becomes one trajectory.
      (b) Multi-trajectory: trajectory blocks delimited by lines beginning
          with `# trajectory` (case-sensitive). Each block contributes one
          trajectory to the returned list.

    Missing files are tolerated with a warning — replay just becomes a
    no-op (returns []).
    """
    if not os.path.isfile(path):
        print(f"[VecPyBoyEnv] action_replay file not found, skipping: {path}")
        return []

    trajectories = []
    current = None  # None until we see content or a marker

    def _flush():
        nonlocal current
        if current is not None and len(current) > 0:
            trajectories.append(current)
        current = None

    with open(path, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith(_TRAJECTORY_MARKER):
                _flush()
                current = []
                continue
            if not stripped or stripped.startswith("#"):
                continue
            if current is None:
                current = []
            current.append(int(stripped))
    _flush()
    return trajectories


def write_actions_file(path, trajectories, metadata=None):
    """Write a list of action trajectories to a `.steps` file using the
    multi-trajectory format. `metadata` (optional) is a list parallel to
    `trajectories`; each entry is rendered as a `# key=value` line after
    the trajectory header.
    """
    trajectories = [list(t) for t in trajectories if t]
    if not trajectories:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for i, traj in enumerate(trajectories):
            f.write(f"{_TRAJECTORY_MARKER} {i}\n")
            if metadata is not None and i < len(metadata) and metadata[i]:
                for k, v in metadata[i].items():
                    f.write(f"# {k}={v}\n")
            for a in traj:
                f.write(f"{int(a)}\n")


def _pre_reset_location(env):
    """(map_bank, map_num, X, Y) of the episode that is ENDING, as raw ints.

    Read from ``env._last_env_vars`` — the raw RAM variables that
    ``_calculate_fitness`` stored on the ending step — so the caller must
    capture this BEFORE the worker's auto-reset. ``env.reset()`` runs
    ``_calculate_fitness`` again and overwrites that dict with the NEXT
    episode's location, which for a Go-Explore-seeded worker is a frontier
    snapshot deep in already-solved territory; a stagnation histogram built
    from the post-reset row would report where episodes restart rather than
    where they stall.

    Raw integers are used in preference to decoding the normalised ``/255.0``
    map fields back out of the RAM observation vector. A component that is
    genuinely unavailable (no RAM read yet, key absent, unreadable value) is
    ``None``, never 0: map bank 0 and cell (0, 0) are real coordinates.
    """
    env_vars = getattr(env, "_last_env_vars", None) or {}
    location = []
    for key in ("map_bank", "map_num", "X", "Y"):
        try:
            location.append(int(env_vars[key]))
        except (KeyError, TypeError, ValueError):
            location.append(None)
    return tuple(location)


def _worker(remote, config, env_idx):
    """Subprocess entry. Owns a single env and serves command messages.

    Protocol:
      ("init", None)               -> ("init_ok", (image_shape, ram_dim, action_size)) | ("error", tb)
      ("reset", None)              -> ("ok", obs_dict)
      ("step", action)             -> ("ok", (obs_dict, reward, done, terminal_info))   # auto-resets on done
                                       `terminal_info` is None when done is False; on done it is
                                       (n_flag_goals_completed, n_pokedex_goals_completed,
                                        n_goals_target) captured just before auto-reset clobbers
                                       the env. Needed by the agent because the returned obs_dict
                                       is the post-reset observation (the terminal obs is lost).
                                       n_goals_target here is informational only — there is no
                                       hard target in the new design; this is the config metric
                                       used for plotting completion fraction.
      ("set_state_path", (path, seeded)) -> ("ok", None)
                                       Takes effect on the next reset (including auto-reset on done).
      ("enable_record", (folder, use_ep_num, record_format))
                                   -> ("ok", None)
      ("close", None)              -> ("ok", None) and worker exits
    """
    env = None
    try:
        env = PyBoyEnvironment(config)
        remote.send(
            (
                "init_ok",
                (
                    env.output_shape(),
                    env.ram_observation_shape()[0],
                    env.action_space.n,
                ),
            )
        )

        def do_reset():
            return env.reset()

        while True:
            cmd, payload = remote.recv()
            if cmd == "reset":
                obs = do_reset()
                remote.send(("ok", obs))
            elif cmd == "step":
                obs, reward, done, truncated = env.step(int(payload))
                terminal_info = None
                if done:
                    # Snapshot terminal progress before the auto-reset
                    # replaces obs with the post-reset observation.
                    rc = env.reward_calculator
                    budget_truncated = bool(getattr(rc, "truncation_cause", None) == "budget")
                    # WHERE the episode ended, captured before do_reset()
                    # below replaces the env's raw RAM variables with the
                    # next episode's (see _pre_reset_location).
                    _final_location = _pre_reset_location(env)
                    terminal_info = {
                        "n_flag": int(rc.n_flag_goals_completed()),
                        "n_pokedex": int(rc.n_pokedex_goals_completed()),
                        "n_map": int(rc.n_map_goals_completed()),
                        "n_target": int(config.get("n_goals_target", 0)),
                        # Authoritative "did this episode hit the stage
                        # milestone" signal. Used by the agent to select
                        # best/ on goal-success rate and to gate trajectory
                        # capture. Computed before the auto-reset wipes the
                        # goal state.
                        "goal_success": bool(rc.goals.all_goal_thresholds_met()),
                        # Count of derived-table story-flag fires this episode
                        # (New Bark starter -> egg quest -> gyms ...), NOT the
                        # stage's configured-goal count: rc.flag_goals_completed
                        # only counts flags a stage names as goals, so it is
                        # always 0 in freeform stages and made honest story
                        # progress invisible in the metrics (observed
                        # 2026-07-20). flag_fire_step_log logs one [flag, step]
                        # entry per derived-table 0->1 fire, so its length is
                        # the general "how far did this episode get" signal.
                        "flag_fires": int(len(rc.flag_fire_step_log)),
                        # Monotonic whole-episode coverage. The current novelty
                        # epoch is cleared after story flags to reward purposeful
                        # backtracking and therefore undercounts this metric.
                        "unique_cells": int(len(rc._ever_visited_cells_this_episode)),
                        "unique_maps": int(len(rc.goals._maps_seen_this_episode)),
                        "archive_size": int(env.visit_archive.n_cells_seen()),
                        "reward_breakdown": rc.get_episode_breakdown(),
                        # GAE bootstrap flag. Only a BUDGET truncation (episode
                        # ran out of clock while still progressing) bootstraps
                        # the value of the continuation. Stagnation / battle-
                        # stagnation cut-offs are stuck states: they are
                        # zero-bootstrap terminals, so they report False here
                        # even though env.step's `truncated` bool is True. The
                        # agent reconstructs the per-step bootstrap mask from
                        # this. truncation_cause carries the raw reason for
                        # logging / analysis.
                        "truncated": budget_truncated,
                        "truncation_cause": getattr(rc, "truncation_cause", None),
                        # How close to the stagnation-truncation limit this
                        # episode was when it ended, 0-1 (same value the
                        # policy observes as `stagnation_clock`). Tracked even
                        # on episodes that did NOT truncate for stagnation, so
                        # the trend over training shows whether the agent is
                        # learning to avoid getting stuck in the first place
                        # (declining) vs. just getting rescued more reliably
                        # once stuck (flat/rising stuck_truncation_rate but
                        # declining severity here would be a mixed signal).
                        "final_stagnation_clock": float(rc.stagnation_fraction()),
                        # Settle-stepping health (settle.py): emulated frames
                        # this episode, steps that hit the frame cap (should
                        # stay ~0) and frames the game played itself.
                        "step_frames": int(getattr(env._stepper, "episode_frames", 0)),
                        "capped_steps": int(getattr(env._stepper, "capped_steps", 0)),
                        "auto_frames": int(getattr(env._stepper, "episode_auto_frames", 0)),
                        # End-of-episode location, pre-reset. visited_cells /
                        # visited_maps below are SORTED sets, so neither the
                        # chronology nor the final entry is recoverable from
                        # them; these four are what make "where do episodes
                        # stall" answerable. Diagnostic-only per-episode
                        # values that never reach the canonical archive, so
                        # the corrupt-WRAM guard below leaves them alone (that
                        # episode is already tagged truncation_cause="corrupt").
                        # None, never 0, per component when unreadable.
                        "final_map_bank": _final_location[0],
                        "final_map_num": _final_location[1],
                        "final_x": _final_location[2],
                        "final_y": _final_location[3],
                        # Cells/maps GENUINELY visited this episode, for the
                        # agent's canonical visit-archive merge (the env's
                        # archive is a read-only replica refreshed by
                        # set_visit_archive broadcasts).
                        "visited_cells": sorted(rc._cells_to_record),
                        "visited_maps": sorted(rc._maps_to_record),
                        # Step at which each goal rung fired this episode
                        # (excludes snapshot-seeded progress) — for
                        # bottleneck-rung / time-budget analysis.
                        "goal_fire_steps": list(rc.goal_fire_steps),
                        # [flag_num, step] for every derived-table flag fire
                        # this episode, unconditioned on the stage's goal
                        # list — the time-to-rung series for goal-less
                        # (freeform) stages, where goal_fire_steps is empty.
                        "flag_fire_steps": list(rc.flag_fire_step_log),
                        # [rung, step] for map / trainer story milestones
                        # (Rewards.milestone_fire_step_log).
                        "milestone_fire_steps": list(rc.milestone_fire_step_log),
                        # Diagnostic-only: genuine run-wide first-ever
                        # milestone fires this episode, for reconstructing a
                        # discovery-order graph after the run (see
                        # Rewards._discoveries_this_episode).
                        "discoveries": rc.get_discoveries(),
                        # This episode's milestone state, merged by the
                        # agent into visit_archive's run-wide ledger — what
                        # makes "discoveries" above correct (see
                        # Rewards.get_milestone_state).
                        "milestone_state": rc.get_milestone_state(),
                        # Discrete rare-event counts this episode (trainer
                        # wins, catches, new-species vs duplicate) — plotting
                        # only, see Rewards.get_episode_event_counts.
                        "episode_event_counts": rc.get_episode_event_counts(),
                        # Go-Explore frontier save-states captured this episode
                        # (empty unless goexplore_enabled). The agent curates
                        # these into a pool it seeds workers from.
                        "frontier_captures": env.get_frontier_captures(),
                    }
                    if getattr(rc, "corrupt", False):
                        # Garbage WRAM (see Rewards corruption guard): keep the
                        # episode in the metrics, but never let its cells,
                        # milestones, discoveries or save-states reach the
                        # canonical archive / frontier pool.
                        terminal_info["visited_cells"] = []
                        terminal_info["visited_maps"] = []
                        terminal_info["discoveries"] = []
                        terminal_info["milestone_fire_steps"] = []
                        terminal_info["frontier_captures"] = []
                        terminal_info["milestone_state"] = {
                            "flags_fired": [],
                            "pokedex_seen_max": 0,
                            "pokedex_owned_max": 0,
                            "level_max": 0,
                            "key_items_max": 0,
                            "milestone_fires": [],
                        }
                    if budget_truncated:
                        # Preserve the actual continuation state before
                        # auto-reset replaces it. PPO must bootstrap this
                        # observation, never the fresh episode's observation.
                        terminal_info["terminal_observation"] = {
                            "image": np.asarray(obs["image"]).copy(),
                            "ram": np.asarray(obs["ram"]).copy(),
                        }
                    obs = do_reset()
                remote.send(("ok", (obs, float(reward), bool(done), terminal_info)))
            elif cmd == "set_state_path":
                if isinstance(payload, (tuple, list)):
                    path, episode_seeded = payload
                else:  # legacy in-process callers
                    path, episode_seeded = payload, False
                env.set_state_path(path, episode_seeded=episode_seeded)
                remote.send(("ok", None))
            elif cmd == "set_visit_archive":
                # Replace the read-only replica with the agent's canonical
                # table. Full-table replace is self-healing (no drift).
                env.visit_archive.load_state(payload or {})
                remote.send(("ok", None))
            elif cmd == "set_domain_balancer_state":
                # One-time seed at process start (not a per-rollout sync —
                # the balancer stays per-worker-local after this). Restores
                # the reward-scale estimate across a process restart so it
                # doesn't snap back to its under-informed initial state.
                env.domain_balancer.load_state_dict(payload or {})
                remote.send(("ok", None))
            elif cmd == "get_domain_balancer_state":
                remote.send(("ok", env.domain_balancer.state_dict()))
            elif cmd == "enable_record":
                folder, use_ep_num, record_format = payload
                env.enable_record(folder, use_ep_num, record_format=record_format)
                remote.send(("ok", None))
            elif cmd == "close":
                remote.send(("ok", None))
                break
            else:
                remote.send(("error", f"unknown cmd {cmd!r}"))
    except Exception:
        try:
            remote.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            remote.close()
        except Exception:
            pass


def _load_replay_pool(paths):
    """Resolve `action_replay_paths` to a flat list of trajectories.

    Each path is glob-expanded; each resolved file is parsed into one or
    more trajectories (see `_load_actions_file`); the trajectories from
    all files are concatenated. Workers sample uniformly from this pool.
    Returns (expanded_paths, trajectories).

    A configured path that resolves to NOTHING is treated by intent:
      - a glob pattern (contains ``*?[``) legitimately matching zero files
        is a warning (the pool just stays empty for that entry);
      - an explicit (non-glob) path that does not exist is a HARD ERROR —
        this is the class of silent failure that let a curriculum stage
        train with no warm-start because its seed file was missing.
    """
    expanded = []
    for p in paths or []:
        matched = glob.glob(p)
        if matched:
            expanded.extend(sorted(matched))
        elif any(ch in p for ch in "*?["):
            print(f"[VecPyBoyEnv] action_replay glob matched nothing: {p}")
        else:
            raise FileNotFoundError(
                f"Configured action_replay path does not exist: {p}. "
                "Fix the path or remove it from action_replay_paths "
                "(an explicit seed file must exist; only glob patterns may "
                "legitimately match zero files)."
            )

    trajectories = []
    for path in expanded:
        trajectories.extend(_load_actions_file(path))
    return expanded, trajectories


class VecPyBoyEnv:
    """Vectorised PyBoy env with auto-reset and dict observations.

    Use like:
        vec = VecPyBoyEnv(config, num_envs=4)
        obs = vec.reset()                       # {"image": (N, C, H, W), "ram": (N, D)}
        obs, rew, done = vec.step(actions)      # actions shape (N,)
        vec.close()

    Multi-state pool: when config supplies `state_paths` (list of save-state
    file paths), workers are assigned states round-robin at init. Subsequent
    `set_env_state(env_idx, path)` calls cycle a worker's state on its next
    reset. `state_indices` is exposed so the agent can tag per-episode
    metrics with the state each env is currently running.

    All workers are probe envs — every episode starts from the true origin,
    measuring honest from-scratch competence. `probe_flags` exposes the
    assignment (all True).
    """

    def __init__(self, config, num_envs):
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = num_envs
        self.config = config
        self._closed = False

        # Resolve the state pool. A single `state_path` (legacy) is still
        # supported and treated as a one-element pool.
        state_paths = config.get("state_paths")
        if not state_paths:
            state_paths = [config["state_path"]]
        self.state_paths = list(state_paths)

        # Round-robin: worker i starts with state_paths[i % len(pool)].
        self.state_indices = [i % len(self.state_paths) for i in range(num_envs)]

        self.probe_flags = [True] * num_envs

        ctx = mp.get_context("spawn")
        self._remotes = []
        self._workers = []

        for i in range(num_envs):
            parent_remote, child_remote = ctx.Pipe()
            # Each worker boots with its assigned state. We pass a config
            # *copy* with state_path overridden so the worker's env is
            # initialised against the right state file from the start.
            worker_config = dict(config)
            worker_config["state_path"] = self.state_paths[self.state_indices[i]]
            worker = ctx.Process(target=_worker, args=(child_remote, worker_config, i), daemon=True)
            worker.start()
            child_remote.close()
            self._remotes.append(parent_remote)
            self._workers.append(worker)

        image_shapes = []
        ram_dims = []
        action_sizes = []
        for remote in self._remotes:
            tag, payload = remote.recv()
            if tag != "init_ok":
                self._hard_terminate()
                raise RuntimeError(f"Vec env worker init failed:\n{payload}")
            img_shape, ram_dim, asize = payload
            image_shapes.append(img_shape)
            ram_dims.append(ram_dim)
            action_sizes.append(asize)

        if len(set(action_sizes)) != 1:
            self._hard_terminate()
            raise RuntimeError(f"Workers disagree on action size: {action_sizes}")
        if len(set(tuple(s) for s in image_shapes)) != 1:
            self._hard_terminate()
            raise RuntimeError(f"Workers disagree on image shape: {image_shapes}")
        if len(set(ram_dims)) != 1:
            self._hard_terminate()
            raise RuntimeError(f"Workers disagree on RAM dim: {ram_dims}")

        self._output_shape = image_shapes[0]
        self._ram_dim = ram_dims[0]
        self._action_size = action_sizes[0]

    def output_shape(self):
        return self._output_shape

    def ram_observation_shape(self):
        return (self._ram_dim,)

    @property
    def action_size(self):
        return self._action_size

    def reset(self):
        for remote in self._remotes:
            remote.send(("reset", None))
        obs_list = [self._recv_ok(remote) for remote in self._remotes]
        return self._stack_obs(obs_list)

    def step(self, actions):
        """Step all envs in lock-step.

        Returns
        -------
        obs : dict of stacked arrays
        rewards : (N,) float32
        dones : (N,) bool
        terminal_infos : list[Optional[dict]] length N
            For envs that finished an episode on this step, the terminal
            progress dict (goal counts, goal_success, reward_breakdown,
            truncated, ...). None for envs that did not finish.
        """
        if len(actions) != self.num_envs:
            raise ValueError(f"step expected {self.num_envs} actions, got {len(actions)}")
        for remote, action in zip(self._remotes, actions):
            remote.send(("step", int(action)))
        obs_list, rew_list, done_list, terminal_infos = [], [], [], []
        for remote in self._remotes:
            obs, reward, done, terminal_info = self._recv_ok(remote)
            obs_list.append(obs)
            rew_list.append(reward)
            done_list.append(done)
            terminal_infos.append(terminal_info)
        return (
            self._stack_obs(obs_list),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(done_list, dtype=bool),
            terminal_infos,
        )

    def set_env_state(self, env_idx, state_path, episode_seeded=False):
        """Tell a worker to load a different save-state on its next reset.

        The current episode finishes normally; on its next auto-reset the
        worker swaps in the new state. The agent should also update
        `state_indices[env_idx]` (use set_env_state_index for atomicity).
        """
        if not (0 <= env_idx < self.num_envs):
            raise IndexError(env_idx)
        self._remotes[env_idx].send(("set_state_path", (state_path, bool(episode_seeded))))
        self._recv_ok(self._remotes[env_idx])

    def set_env_state_index(self, env_idx, state_idx):
        """Cycle env `env_idx` to state_paths[state_idx] on its next reset."""
        if not (0 <= state_idx < len(self.state_paths)):
            raise IndexError(state_idx)
        self.set_env_state(env_idx, self.state_paths[state_idx], episode_seeded=False)
        self.state_indices[env_idx] = state_idx

    def set_visit_archive(self, state):
        """Broadcast the agent's canonical visit-archive table to every
        worker (full-table replace of each read-only replica). Called once
        per rollout when the table changed — staleness is bounded by one
        rollout and only affects the novelty heuristic, never correctness
        (the once-per-episode gate is worker-local).
        """
        for remote in self._remotes:
            remote.send(("set_visit_archive", state))
        for remote in self._remotes:
            self._recv_ok(remote)

    def set_domain_balancer_state(self, state):
        """One-time seed of every worker's domain-reward-balancer state
        (not a per-rollout broadcast like `set_visit_archive` — the
        balancer is intentionally per-worker-local after this). Used at
        process start to restore the reward-scale estimate across a
        restart instead of letting it reset to its under-informed initial
        state (see DomainRewardBalancer.merge_states)."""
        for remote in self._remotes:
            remote.send(("set_domain_balancer_state", state))
        for remote in self._remotes:
            self._recv_ok(remote)

    def get_domain_balancer_states(self):
        """Query every worker's current domain-reward-balancer state, for
        the agent to merge and persist at checkpoint-save time."""
        for remote in self._remotes:
            remote.send(("get_domain_balancer_state", None))
        return [self._recv_ok(remote) for remote in self._remotes]

    @staticmethod
    def _stack_obs(obs_list):
        """Stack a list of per-env dict observations into batched dict."""
        return {
            "image": np.stack([o["image"] for o in obs_list]),
            "ram": np.stack([o["ram"] for o in obs_list]),
        }

    def enable_record(self, folder, use_episode_number=True, env_idx=0, record_format="images"):
        """Turn on per-step recording for one env (usually #0 for low cost).
        ``record_format``: "images" (per-step PNGs) or "log" (lightweight
        per-step CSV — see PoliwhiRL.utils.visuals.open_trajectory_log)."""
        if not (0 <= env_idx < self.num_envs):
            raise IndexError(env_idx)
        self._remotes[env_idx].send(("enable_record", (folder, use_episode_number, record_format)))
        self._recv_ok(self._remotes[env_idx])

    def close(self):
        if self._closed:
            return
        self._closed = True
        for remote in self._remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for remote in self._remotes:
            try:
                remote.recv()
            except (EOFError, OSError):
                pass
        for worker in self._workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=2)
        for remote in self._remotes:
            try:
                remote.close()
            except OSError:
                pass

    def __del__(self):
        # Belt-and-braces; explicit close() is still preferred.
        try:
            self.close()
        except Exception:
            pass

    def _recv_ok(self, remote):
        tag, payload = remote.recv()
        if tag == "error":
            self._hard_terminate()
            raise RuntimeError(f"Vec env worker raised:\n{payload}")
        if tag != "ok":
            self._hard_terminate()
            raise RuntimeError(f"Unexpected vec env reply: {tag}")
        return payload

    def _hard_terminate(self):
        for worker in self._workers:
            try:
                worker.terminate()
            except Exception:
                pass
        for worker in self._workers:
            try:
                worker.join(timeout=2)
            except Exception:
                pass
