#!/usr/bin/env python3
"""Train a from-scratch PPO agent on a Gymnasium environment."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

from ppo.buffer import RolloutBuffer
from ppo.config import Config
from ppo.ppo import PPOAgent
from ppo.utils import (
    capture_rng_state,
    extract_final_observations,
    load_checkpoint,
    make_vector_env,
    resolve_checkpoint_path,
    resolve_device,
    restore_rng_state,
    save_checkpoint,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="YAML configuration")
    parser.add_argument(
        "--resume",
        default=None,
        help="Checkpoint path, or 'auto' for the run's latest.pt",
    )
    parser.add_argument("--output-dir", default=None, help="Override train.output_dir")
    parser.add_argument("--run-name", default=None, help="Override train.run_name")
    parser.add_argument("--device", default=None, help="Override train.device")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    return parser.parse_args()


def _apply_cli_overrides(config: Config, args: argparse.Namespace) -> Config:
    if args.output_dir is not None:
        config.train.output_dir = args.output_dir
    if args.run_name is not None:
        config.train.run_name = args.run_name
    if args.device is not None:
        config.train.device = args.device
    if args.num_envs is not None:
        config.env.num_envs = args.num_envs
    if args.num_steps is not None:
        config.ppo.num_steps = args.num_steps
    if args.total_timesteps is not None:
        config.ppo.total_timesteps = args.total_timesteps
    config.validate()
    return config


def train(config: Config, resume_reference: Optional[str] = None) -> None:
    """Run training and save checkpoints under the configured run directory."""
    config.validate()
    torch.set_num_threads(config.train.torch_num_threads)
    seed_everything(config.seed)
    device = resolve_device(config.train.device)

    run_dir = Path(config.train.output_dir) / config.train.run_name
    checkpoint_dir = run_dir / "checkpoints"
    tensorboard_dir = run_dir / "tensorboard"
    resume_reference = resume_reference or config.train.resume
    resume_path = None
    if resume_reference:
        resume_path = resolve_checkpoint_path(resume_reference, checkpoint_dir)
    elif (checkpoint_dir / "latest.pt").exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing run at {run_dir}. "
            "Use --resume for that run or choose a different --run-name."
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)

    envs = None
    writer = None
    try:
        envs, observations = make_vector_env(
            env_id=config.env.id,
            num_envs=config.env.num_envs,
            seed=config.seed,
            max_episode_steps=config.env.max_episode_steps,
        )
        observation_shape = envs.single_observation_space.shape
        if not observation_shape or len(observation_shape) != 1:
            raise ValueError("PPO currently expects flat observation spaces")
        obs_dim = int(observation_shape[0])
        if not hasattr(envs.single_action_space, "n"):
            raise ValueError("PPO currently expects a discrete action space")
        action_dim = int(envs.single_action_space.n)

        agent = PPOAgent(obs_dim, action_dim, config, device)
        buffer = RolloutBuffer(
            num_envs=config.env.num_envs,
            num_steps=config.ppo.num_steps,
            obs_dim=obs_dim,
            device=device,
        )

        start_iteration = 1
        global_step = 0
        recent_returns = deque(maxlen=100)
        episode_returns = np.zeros(config.env.num_envs, dtype=np.float64)
        episode_lengths = np.zeros(config.env.num_envs, dtype=np.int64)

        if resume_path is not None:
            checkpoint = load_checkpoint(str(resume_path), map_location="cpu")
            agent.model.load_state_dict(checkpoint["model_state_dict"])
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_iteration = int(checkpoint["iteration"]) + 1
            global_step = int(checkpoint["global_step"])
            if checkpoint.get("rng_state") is not None:
                restore_rng_state(checkpoint["rng_state"])
            recent_returns = deque(
                checkpoint.get("recent_returns", []), maxlen=100
            )
            saved_returns = np.asarray(
                checkpoint.get("episode_returns", []), dtype=np.float64
            )
            saved_lengths = np.asarray(
                checkpoint.get("episode_lengths", []), dtype=np.int64
            )
            if saved_returns.shape == episode_returns.shape:
                episode_returns = saved_returns
            if saved_lengths.shape == episode_lengths.shape:
                episode_lengths = saved_lengths
            print(
                f"Resumed {resume_path} at iteration {start_iteration - 1}, "
                f"step {global_step}",
                flush=True,
            )

        # Import lazily so --help and non-TensorBoard unit tests do not
        # initialize TensorBoard's native dependencies.
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(tensorboard_dir))
        writer.add_text("config", yaml.safe_dump(config.to_dict(), sort_keys=False))
        print(
            f"Training {config.env.id} on {device} with "
            f"{config.env.num_envs} environments; "
            f"rollout batch={config.rollout_batch_size}, "
            f"iterations={config.num_iterations}",
            flush=True,
        )

        def save_current_checkpoint(iteration: int) -> None:
            payload = {
                "iteration": iteration,
                "global_step": global_step,
                "model_state_dict": agent.model.state_dict(),
                "optimizer_state_dict": agent.optimizer.state_dict(),
                "config": config.to_dict(),
                "rng_state": capture_rng_state(),
                "recent_returns": list(recent_returns),
                "episode_returns": episode_returns.tolist(),
                "episode_lengths": episode_lengths.tolist(),
                "obs_dim": obs_dim,
                "action_dim": action_dim,
            }
            save_checkpoint(
                checkpoint_dir / f"checkpoint_{iteration:06d}.pt", payload
            )
            save_checkpoint(checkpoint_dir / "latest.pt", payload)

        for iteration in range(start_iteration, config.num_iterations + 1):
            completed_this_iteration = []
            for step in range(config.ppo.num_steps):
                observation_tensor = torch.as_tensor(
                    observations, dtype=torch.float32, device=device
                )
                with torch.no_grad():
                    actions, logprobs, _, values = agent.get_action_and_value(
                        observation_tensor
                    )

                next_observations, rewards, terminated, truncated, infos = envs.step(
                    actions.detach().cpu().numpy()
                )
                rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
                terminated = np.asarray(terminated, dtype=bool).reshape(-1)
                truncated = np.asarray(truncated, dtype=bool).reshape(-1)
                dones = terminated | truncated
                stored_next_observations = extract_final_observations(
                    infos, next_observations, dones
                )

                buffer.add(
                    step=step,
                    observations=observation_tensor,
                    next_observations=stored_next_observations,
                    actions=actions,
                    rewards=rewards,
                    terminated=terminated,
                    truncated=truncated,
                    logprobs=logprobs,
                    values=values,
                )
                global_step += config.env.num_envs
                episode_returns += rewards
                episode_lengths += 1

                for index in np.flatnonzero(dones):
                    episode_return = float(episode_returns[index])
                    episode_length = int(episode_lengths[index])
                    completed_this_iteration.append(episode_return)
                    recent_returns.append(episode_return)
                    writer.add_scalar(
                        "charts/episodic_return", episode_return, global_step
                    )
                    writer.add_scalar(
                        "charts/episodic_length", episode_length, global_step
                    )
                    episode_returns[index] = 0.0
                    episode_lengths[index] = 0

                # SyncVectorEnv auto-resets done envs; the next action starts
                # from the returned reset observation, not the final observation.
                observations = next_observations

            # Values of all stored successors let GAE bootstrap truncations.
            with torch.no_grad():
                flat_next_observations = buffer.next_observations.reshape(
                    -1, obs_dim
                )
                _, next_values = agent.model(flat_next_observations)
                next_values = next_values.reshape(
                    config.ppo.num_steps, config.env.num_envs
                )
            buffer.compute_gae(
                next_values,
                gamma=config.ppo.gamma,
                gae_lambda=config.ppo.gae_lambda,
            )
            metrics = agent.update(buffer, iteration)

            if iteration % config.train.log_interval == 0:
                for name, value in metrics.items():
                    writer.add_scalar(f"train/{name}", value, global_step)
                writer.add_scalar(
                    "train/mean_rollout_reward",
                    float(buffer.rewards.mean().detach().cpu()),
                    global_step,
                )
                writer.add_scalar(
                    "train/episodes_this_iteration",
                    len(completed_this_iteration),
                    global_step,
                )
                if recent_returns:
                    writer.add_scalar(
                        "train/recent_episodic_return",
                        float(np.mean(list(recent_returns))),
                        global_step,
                    )
                recent_mean = (
                    f" | recent return {np.mean(list(recent_returns)):.2f}"
                    if recent_returns
                    else ""
                )
                print(
                    f"iteration {iteration}/{config.num_iterations} | "
                    f"step {global_step} | "
                    f"policy loss {metrics['policy_loss']:.4f}{recent_mean}",
                    flush=True,
                )

            if (
                iteration % config.train.checkpoint_interval == 0
                or iteration == config.num_iterations
            ):
                save_current_checkpoint(iteration)
                print(f"Saved checkpoint for iteration {iteration}", flush=True)

        if start_iteration > config.num_iterations:
            print("Checkpoint already reached the configured total timesteps.")
    finally:
        if writer is not None:
            writer.close()
        if envs is not None:
            envs.close()


def main() -> None:
    args = parse_args()
    config = Config.from_yaml(args.config)
    config = _apply_cli_overrides(config, args)
    train(config, resume_reference=args.resume)


if __name__ == "__main__":
    main()
