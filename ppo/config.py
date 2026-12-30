"""Configuration objects and validation for the PPO project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class EnvConfig:
    id: str = "LunarLander-v3"
    num_envs: int = 8
    max_episode_steps: Optional[int] = 1000


@dataclass
class NetworkConfig:
    hidden_sizes: List[int] = field(default_factory=lambda: [64, 64])
    activation: str = "tanh"
    shared: bool = False


@dataclass
class PPOConfig:
    total_timesteps: int = 1_048_576
    num_steps: int = 128
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 256
    normalize_advantages: bool = True
    value_clip: bool = True


@dataclass
class TrainConfig:
    device: str = "cpu"
    output_dir: str = "runs"
    run_name: str = "lunar_lander"
    checkpoint_interval: int = 10
    log_interval: int = 1
    torch_num_threads: int = 4
    resume: Optional[str] = None


@dataclass
class EvaluationConfig:
    episodes: int = 100
    seed: int = 123
    deterministic: bool = True
    render_mode: Optional[str] = None


@dataclass
class Config:
    seed: int = 42
    env: EnvConfig = field(default_factory=EnvConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        self.validate()

    @property
    def rollout_batch_size(self) -> int:
        return self.env.num_envs * self.ppo.num_steps

    @property
    def num_iterations(self) -> int:
        return self.ppo.total_timesteps // self.rollout_batch_size

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a YAML mapping")

        section_types = {
            "env": EnvConfig,
            "network": NetworkConfig,
            "ppo": PPOConfig,
            "train": TrainConfig,
            "evaluation": EvaluationConfig,
        }
        known_keys = {"seed", *section_types.keys()}
        unknown = set(data) - known_keys
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")

        kwargs: Dict[str, Any] = {"seed": data.get("seed", 42)}
        for name, section_type in section_types.items():
            section_data = data.get(name, {}) or {}
            if not isinstance(section_data, dict):
                raise ValueError(f"Configuration section '{name}' must be a mapping")
            valid_keys = {item.name for item in fields(section_type)}
            unknown_section_keys = set(section_data) - valid_keys
            if unknown_section_keys:
                raise ValueError(
                    f"Unknown keys in '{name}': {sorted(unknown_section_keys)}"
                )
            kwargs[name] = section_type(**section_data)
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not self.env.id:
            raise ValueError("env.id cannot be empty")
        if self.env.num_envs < 1:
            raise ValueError("env.num_envs must be at least 1")
        if self.env.max_episode_steps is not None and self.env.max_episode_steps < 1:
            raise ValueError("env.max_episode_steps must be positive or null")

        if not self.network.hidden_sizes or any(size < 1 for size in self.network.hidden_sizes):
            raise ValueError("network.hidden_sizes must contain positive integers")
        if self.network.activation not in {"tanh", "relu", "elu"}:
            raise ValueError("network.activation must be tanh, relu, or elu")
        if not isinstance(self.network.shared, bool):
            raise ValueError("network.shared must be a boolean")

        ppo = self.ppo
        if ppo.total_timesteps < 1 or ppo.num_steps < 1:
            raise ValueError("total_timesteps and num_steps must be positive")
        if self.rollout_batch_size < 1:
            raise ValueError("The rollout batch size must be positive")
        if ppo.total_timesteps % self.rollout_batch_size != 0:
            raise ValueError(
                "ppo.total_timesteps must be divisible by "
                "env.num_envs * ppo.num_steps "
                f"({self.rollout_batch_size})"
            )
        if ppo.learning_rate <= 0:
            raise ValueError("ppo.learning_rate must be positive")
        if not 0.0 <= ppo.gamma <= 1.0:
            raise ValueError("ppo.gamma must be between 0 and 1")
        if not 0.0 <= ppo.gae_lambda <= 1.0:
            raise ValueError("ppo.gae_lambda must be between 0 and 1")
        if ppo.clip_coef <= 0:
            raise ValueError("ppo.clip_coef must be positive")
        if ppo.entropy_coef < 0 or ppo.vf_coef < 0:
            raise ValueError("Entropy and value coefficients cannot be negative")
        if ppo.max_grad_norm <= 0:
            raise ValueError("ppo.max_grad_norm must be positive")
        if ppo.update_epochs < 1:
            raise ValueError("ppo.update_epochs must be at least 1")
        if ppo.minibatch_size < 1 or ppo.minibatch_size > self.rollout_batch_size:
            raise ValueError("ppo.minibatch_size must be between 1 and the rollout batch size")
        if self.rollout_batch_size % ppo.minibatch_size != 0:
            raise ValueError(
                "The rollout batch size must be divisible by ppo.minibatch_size"
            )

        train = self.train
        if not train.device:
            raise ValueError("train.device cannot be empty")
        if not train.output_dir or not train.run_name:
            raise ValueError("train.output_dir and train.run_name cannot be empty")
        if train.checkpoint_interval < 1 or train.log_interval < 1:
            raise ValueError("Checkpoint and log intervals must be positive")
        if train.torch_num_threads < 1:
            raise ValueError("train.torch_num_threads must be positive")
        if self.evaluation.episodes < 1:
            raise ValueError("evaluation.episodes must be at least 1")
