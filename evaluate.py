#!/usr/bin/env python3
"""Evaluate a PPO checkpoint, defaulting to 100 deterministic episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ppo.config import Config
from ppo.networks import ActorCritic
from ppo.utils import load_checkpoint, make_env, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint to evaluate")
    parser.add_argument(
        "--config",
        default=None,
        help="YAML fallback when the checkpoint has no stored configuration",
    )
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--render", action="store_true", help="Render with human mode")
    parser.add_argument("--output", default=None, help="JSON output path")
    return parser.parse_args()


def evaluate_policy(
    env,
    model: ActorCritic,
    episodes: int,
    seed: int,
    deterministic: bool,
    device: torch.device,
    render: bool = False,
):
    returns = []
    lengths = []
    for episode in range(episodes):
        observations, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        episode_length = 0
        done = False
        if render:
            env.render()
        while not done:
            observation_tensor = torch.as_tensor(
                observations, dtype=torch.float32, device=device
            ).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(observation_tensor)
                if deterministic:
                    action = torch.argmax(logits, dim=-1)
                else:
                    action = torch.distributions.Categorical(logits=logits).sample()
            observations, reward, terminated, truncated, _ = env.step(
                int(action.item())
            )
            episode_return += float(reward)
            episode_length += 1
            done = bool(terminated or truncated)
            if render:
                env.render()
        returns.append(episode_return)
        lengths.append(episode_length)
    return returns, lengths


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")

    if checkpoint.get("config") is not None:
        config = Config.from_dict(checkpoint["config"])
    elif args.config is not None:
        config = Config.from_yaml(args.config)
    else:
        raise ValueError(
            "The checkpoint has no configuration; pass --config with a YAML file"
        )

    if args.device is not None:
        config.train.device = args.device
    if args.episodes is not None:
        config.evaluation.episodes = args.episodes
    if args.seed is not None:
        config.evaluation.seed = args.seed
    config.validate()

    device = resolve_device(config.train.device)
    render_mode = "human" if args.render else config.evaluation.render_mode
    env = make_env(
        env_id=config.env.id,
        seed=config.evaluation.seed,
        max_episode_steps=config.env.max_episode_steps,
        render_mode=render_mode,
    )
    try:
        observation_shape = env.observation_space.shape
        if not observation_shape or len(observation_shape) != 1:
            raise ValueError("Evaluation currently expects flat observations")
        if not hasattr(env.action_space, "n"):
            raise ValueError("Evaluation currently expects a discrete action space")
        model = ActorCritic(
            obs_dim=int(observation_shape[0]),
            action_dim=int(env.action_space.n),
            hidden_sizes=config.network.hidden_sizes,
            activation=config.network.activation,
            shared=config.network.shared,
        ).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        returns, lengths = evaluate_policy(
            env=env,
            model=model,
            episodes=config.evaluation.episodes,
            seed=config.evaluation.seed,
            deterministic=config.evaluation.deterministic,
            device=device,
            render=args.render or render_mode == "human",
        )
    finally:
        env.close()

    returns_array = np.asarray(returns, dtype=np.float64)
    result = {
        "checkpoint": str(checkpoint_path),
        "env_id": config.env.id,
        "episodes": len(returns),
        "seed": config.evaluation.seed,
        "deterministic": config.evaluation.deterministic,
        "mean_return": float(returns_array.mean()),
        "std_return": float(returns_array.std()),
        "min_return": float(returns_array.min()),
        "max_return": float(returns_array.max()),
        "mean_episode_length": float(np.mean(lengths)),
        "success_rate_at_200": float((returns_array >= 200.0).mean()),
        "target_mean_return": 200.0,
        "target_met": bool(returns_array.mean() >= 200.0),
        "returns": returns,
        "episode_lengths": lengths,
    }

    output_path = (
        Path(args.output)
        if args.output is not None
        else checkpoint_path.parent.parent / "evaluation.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    print(
        f"Evaluated {len(returns)} episodes: "
        f"mean return {result['mean_return']:.2f} +/- {result['std_return']:.2f}; "
        f"target 200+ {'met' if result['target_met'] else 'not met'}"
    )
    print(f"Success rate at return >= 200: {result['success_rate_at_200']:.2%}")
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
