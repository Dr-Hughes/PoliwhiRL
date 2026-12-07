# -*- coding: utf-8 -*-
import os


def _resolve_auto_resume(config):
    """Continue from the latest checkpoint already in this run's output
    folder unless one was explicitly requested.

    Makes start/stop/append training the DEFAULT: re-running the same config
    picks up the most recent weights (the main ``Checkpoints/`` dir, which is
    overwritten every ``checkpoint_frequency`` — i.e. the latest, not the
    best-so-far ``Checkpoints/best/``) and continues, so you can stop a run
    and add more rollouts without re-pointing ``load_checkpoint`` by hand.

    Only fires when ``load_checkpoint`` is empty (an explicit path always
    wins) AND a resumable checkpoint actually exists. A brand-new run's empty
    output folder simply starts from scratch. ``erase: true`` wipes the
    folder first (handled in main), so it also correctly starts fresh.
    """
    if config.get("load_checkpoint"):
        return
    ckpt_dir = config.get("checkpoint")
    if not ckpt_dir:
        return
    if os.path.isfile(os.path.join(ckpt_dir, "actor_critic.pth")) and os.path.isfile(
        os.path.join(ckpt_dir, "info.pth")
    ):
        config["load_checkpoint"] = ckpt_dir
        print(f"[PPO] Auto-resuming from latest checkpoint: {ckpt_dir}")


def _resolve_auto_gamma(config):
    """``ppo_gamma: "auto"`` derives the discount from the episode budget:
    gamma = 1 - 4/episode_length, capped at 0.999 (a ~1000-step credit
    horizon), matching the 0.998–0.999 the game-beating Pokémon-RL runs use.

    The previous cap of 0.995 pinned the horizon at ~200 steps regardless of
    episode length. Milestones (leave house -> starter -> route -> next town)
    are typically hundreds-to-thousands of steps apart, so at 0.995 their
    discounted value at decision time was ~0 and the critic simply learned to
    predict the dense exploration return, never the directed milestones — the
    single biggest structural barrier to progressing through the game rather
    than wandering (2026-07-16 diagnosis)."""
    gamma = config.get("ppo_gamma", 0.99)
    if isinstance(gamma, str):
        ep_len = int(config["episode_length"])
        config["ppo_gamma"] = min(0.999, 1.0 - 4.0 / max(ep_len, 8))
        print(
            f"[PPO] ppo_gamma=auto resolved to {config['ppo_gamma']:.5f} "
            f"(episode_length={ep_len})"
        )


def _resolve_checkpoint_story_rank(config):
    """``checkpoint_story_rank_from: <info.pth>`` builds the empirical story
    order (Rewards.checkpoint_story_rank) from that run's discovery log.
    Done on every start, resumes included, so workers always have it."""
    src = config.get("checkpoint_story_rank_from")
    if not src or config.get("checkpoint_story_rank"):
        return
    import torch
    from PoliwhiRL.checkpoints import story_ranks_from_discovery_log

    info = torch.load(src, map_location="cpu", weights_only=False)
    log = (info.get("episode_data") or {}).get("discovery_log") or info.get("discovery_log")
    ranks = story_ranks_from_discovery_log(log)
    config["checkpoint_story_rank"] = {str(f): r for f, r in ranks.items()}
    order = " < ".join(str(f) for f in sorted(ranks, key=ranks.get))
    print(f"[PPO] checkpoint story rank from {src}: {order}")


def setup_and_train_PPO(config):
    from PoliwhiRL.environment import PyBoyEnvironment as Env
    from PoliwhiRL.agents.PPO import VecPPOAgent

    _resolve_auto_resume(config)
    _resolve_auto_gamma(config)
    _resolve_checkpoint_story_rank(config)

    # Probe shape/action size with a single short-lived env. The vec wrapper
    # spins up its own worker processes — there is ONE training
    # implementation; num_envs == 1 just runs a single worker (as a pure
    # probe, no snapshot seeding).
    env = Env(config)
    try:
        state_shape = env.output_shape()
        ram_obs_dim = env.ram_observation_shape()[0]
        num_actions = env.action_space.n
    finally:
        env.close()

    # Make the RAM dim available to downstream constructors (model, buffers,
    # agents) without requiring them to call env again.
    config["ram_obs_dim"] = ram_obs_dim

    agent = VecPPOAgent(state_shape, num_actions, config)

    if config["load_checkpoint"]:
        agent.load_model(config["load_checkpoint"])
    elif config.get("warm_start_from"):
        # Only when there is nothing to resume: once this run has written its
        # own checkpoint, auto-resume takes over and the warm start is inert.
        agent.warm_start(
            config["warm_start_from"],
            reset_value_head=bool(config.get("warm_start_reset_value_head", True)),
            archive_path=config.get("warm_start_archive") or None,
            restore_curriculum=bool(config.get("warm_start_curriculum", True)),
        )

    agent.train_agent()
    return agent.model
