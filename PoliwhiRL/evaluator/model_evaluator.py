# -*- coding: utf-8 -*-
"""Inference-only model runner.

Loads a trained checkpoint and executes it stochastically (sampling from the
policy distribution, matching training-time action selection) through an
environment, recording PNG screenshots at every step. No PPO update
machinery is involved — it's a pure playthrough recorder.
"""

import os
import random

from PoliwhiRL.environment import PyBoyEnvironment as Env
from PoliwhiRL.models.PPO import PPOModel
import torch


def run_inference(config):
    """Run a trained model in inference mode and record PNG outputs.

    Args:
        config: Merged configuration dict with at minimum:
            - load_checkpoint (str): path to checkpoint directory containing
              actor_critic.pth. Must also have info.pth for shape metadata,
              or the config must supply ram_obs_dim and action_size.
            - episode_length (int): max steps per run.
            - output_base_dir / record_path: where to write PNGs.
    """
    checkpoint = config["load_checkpoint"]
    if not checkpoint:
        raise ValueError(
            "Inference mode requires 'load_checkpoint' pointing to a "
            "checkpoint directory (containing actor_critic.pth)."
        )

    # Probe env for shapes.
    probe = Env(config)
    try:
        state_shape = probe.output_shape()
        ram_obs_dim = probe.ram_observation_shape()[0]
        num_actions = probe.action_space.n
    finally:
        probe.close()

    # Ensure the config has the keys PPOModel needs.
    config.setdefault("ram_obs_dim", ram_obs_dim)

    input_shape = state_shape  # (C, H, W) or (18, 20) tilemap

    # Build model and load weights only.
    model = PPOModel(input_shape, num_actions, config)
    _load_actor_critic_only(model, checkpoint)

    model.actor_critic.eval()

    episode_length = config.get("episode_length", 50)
    record_path = config.get("record_path", "Runs")
    num_runs_cfg = int(config.get("num_inference_runs", 1))

    print(
        f"Inference: checkpoint={checkpoint}, episode_length={episode_length}, "
        f"runs={num_runs_cfg}"
    )

    successes = 0
    milestone_hits = {}  # label -> count met across runs
    milestone_order = []
    for run_idx in range(num_runs_cfg):
        ok, statuses = _run_single(
            model, config, episode_length, record_path, run_idx, num_runs_cfg
        )
        successes += 1 if ok else 0
        for label, met in statuses:
            if label not in milestone_hits:
                milestone_hits[label] = 0
                milestone_order.append(label)
            if met:
                milestone_hits[label] += 1
    rate = successes / max(1, num_runs_cfg)
    print(
        f"Full-run success rate: {successes}/{num_runs_cfg} ({rate:.0%}) — all "
        f"milestones in one unseeded run from the game start."
    )
    if milestone_order:
        print("Per-milestone reach rate (forgetting detector):")
        for label in milestone_order:
            hits = milestone_hits[label]
            mrate = hits / max(1, num_runs_cfg)
            print(f"    {label}: {hits}/{num_runs_cfg} ({mrate:.0%})")


def _load_actor_critic_only(model, checkpoint):
    """Load only the actor_critic weights (skip optimizer/scheduler)."""
    weight_path = os.path.join(checkpoint, "actor_critic.pth")
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(
            f"No actor_critic.pth found at {weight_path}. "
            "Ensure load_checkpoint points to a checkpoint directory."
        )
    model.actor_critic.load_state_dict(
        torch.load(weight_path, map_location=model.device, weights_only=True)
    )


def _run_single(model, config, episode_length, record_path, run_idx, total_runs):
    """Execute one full inference run and record PNGs."""
    env = Env(config)
    try:
        env.reset()

        # Replay if configured (walks Rewards forward to curriculum-aligned start).
        replay_paths = config.get("action_replay_paths") or []
        if replay_paths:
            from PoliwhiRL.environment.vec_env import _load_replay_pool

            _, replay_pool = _load_replay_pool(replay_paths)
            if replay_pool:
                traj = replay_pool[random.randrange(len(replay_pool))]
                # Use the full trajectory (no random prefix for inference — we want
                # a deterministic, reproducible starting point).
                if traj:
                    env.replay_actions(traj)

        obs = env.get_observation()
        state, ram = obs["image"], obs["ram"]

        # Single-frame forward with the memory carried across steps, matching
        # the training rollout (vec_ppo_agent.py:884-892, 1005-1013). The
        # trainable sequence_length only batches STORED steps for the BPTT
        # update, so the inference window is length 1: a sliding window *and*
        # carried mems shows the model the last L-1 frames twice in the key set.
        mems = model.init_mems(batch_size=1)

        # Enable recording for every step.
        folder = f"run_{run_idx}" if total_runs > 1 else "inference"
        env.enable_record(folder, use_episode_number=False)

        print(f"Run {run_idx}: starting ({episode_length} steps max)")

        for step in range(episode_length):
            action, mems = _sample_action(model, state[None], ram[None], mems)

            next_obs, reward, done, _ = env.step(action)
            state, ram = next_obs["image"], next_obs["ram"]

            if done:
                # Episode end clears the carried memory, exactly as collection
                # zeroes the done rows (vec_ppo_agent.py:1286-1289). This run is
                # one episode, so nothing is carried past the break either way.
                for layer in range(len(mems)):
                    mems[layer][0].zero_()
                print(f"Run {run_idx}: terminated at step {step + 1} (done)")
                break
        else:
            print(f"Run {run_idx}: completed all {episode_length} steps")

        # Print summary; returns (goal_success, per-milestone statuses).
        return _print_summary(env, run_idx)

    finally:
        env.close()


def _sample_action(model, state_arr, ram_arr, mems):
    """Stochastic action sampling, matching training-time selection exactly
    via PPOModel.get_action (assisted=True by default) -- NOT a separate
    reimplementation of the forward pass. A prior hand-rolled version here
    called model.actor_critic directly and skipped both
    _normalise_base_policy (finite renormalisation) and _behaviour_policy
    (the stuck_action_temperature escalation that's purpose-built to break
    multi-step navigation stalls -- see ppo_model_implementation.py). Without
    it, standalone inference runs were systematically getting stuck (e.g.
    the Route 29 chokepoint) well short of milestones that live training's
    honest episodes reach the majority of the time.
    """
    action, _log_prob, new_mems = model.get_action(state_arr, ram_arr, mems)
    return action, new_mems


def _print_summary(env, run_idx):
    """Print a brief post-run summary.

    Reports goal_success (did this run hit the stage milestone) so a stage's
    competence can be judged on success rate, not reward — the metric best/
    selection now uses. Also dumps the per-source reward breakdown so reward
    farming (e.g. battle/exploration dominating milestones) is visible.
    """
    rc = env.reward_calculator
    goal_success = rc.goals.all_goal_thresholds_met()
    print(
        f"  Run {run_idx}: goal_success={goal_success}, N_goals={rc.N_goals}, "
        f"flag_fires={rc.flag_goals_completed}, "
        f"reward={env._fitness:.2f}, steps={env.steps}, "
        f"truncation_cause={rc.truncation_cause}"
    )
    # Per-milestone breakdown — the forgetting signal. Shows exactly which
    # rung of the ladder this from-scratch run reached vs dropped, instead of
    # a single all-or-nothing boolean.
    statuses = rc.goals.per_goal_status(
        pokedex_seen=getattr(rc, "pokedex_seen", 0),
        pokedex_owned=getattr(rc, "pokedex_owned", 0),
    )
    if statuses:
        parts = ", ".join(f"{'OK ' if met else 'MISS'} {label}" for label, met in statuses)
        print(f"    milestones: {parts}")
    breakdown = rc.get_episode_breakdown()
    nonzero = {k: v for k, v in breakdown.items() if abs(v) > 1e-9}
    if nonzero:
        parts = ", ".join(f"{k}={v:.1f}" for k, v in sorted(nonzero.items()))
        print(f"    reward sources: {parts}")
    return goal_success, statuses
