"""Actor-critic networks implemented with PyTorch."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Type

import torch
from torch import nn
from torch.distributions import Categorical


_ACTIVATIONS: dict = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "elu": nn.ELU,
}


def _activation_type(activation: str) -> Type[nn.Module]:
    if activation not in _ACTIVATIONS:
        raise ValueError(f"Unsupported activation: {activation}")
    return _ACTIVATIONS[activation]


def _make_mlp(
    input_dim: int,
    hidden_sizes: List[int],
    output_dim: int,
    activation: str,
) -> nn.Sequential:
    activation_type = _activation_type(activation)
    layers: List[nn.Module] = []
    current_dim = input_dim
    for width in hidden_sizes:
        layers.append(nn.Linear(current_dim, width))
        layers.append(activation_type())
        current_dim = width
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


def _make_features(
    input_dim: int,
    hidden_sizes: List[int],
    activation: str,
) -> Tuple[nn.Sequential, int]:
    """Build a feature trunk without an output layer for shared PPO models."""
    activation_type = _activation_type(activation)
    layers: List[nn.Module] = []
    current_dim = input_dim
    for width in hidden_sizes:
        layers.append(nn.Linear(current_dim, width))
        layers.append(activation_type())
        current_dim = width
    return nn.Sequential(*layers), current_dim


class ActorCritic(nn.Module):
    """Actor-critic MLPs with separate or shared feature extraction."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Optional[List[int]] = None,
        activation: str = "tanh",
        shared: bool = False,
    ) -> None:
        super().__init__()
        if obs_dim < 1 or action_dim < 2:
            raise ValueError("obs_dim must be positive and action_dim must be at least 2")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.shared = shared
        hidden_sizes = hidden_sizes or [64, 64]

        if shared:
            self.features, feature_dim = _make_features(
                obs_dim, hidden_sizes, activation
            )
            self.actor = nn.Linear(feature_dim, action_dim)
            self.critic = nn.Linear(feature_dim, 1)
        else:
            # Keep this branch's module layout unchanged for old checkpoints.
            self.actor = _make_mlp(obs_dim, hidden_sizes, action_dim, activation)
            self.critic = _make_mlp(obs_dim, hidden_sizes, 1, activation)
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module: nn.Module) -> None:
        if not isinstance(module, nn.Linear):
            return
        if isinstance(self.actor, nn.Linear):
            actor_output = self.actor
            critic_output = self.critic
        else:
            actor_output = self.actor[-1]
            critic_output = self.critic[-1]
        if module is actor_output:
            gain = 0.01
        elif module is critic_output:
            gain = 1.0
        else:
            gain = math.sqrt(2.0)
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.zeros_(module.bias)

    def forward(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if observations.ndim != 2 or observations.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected observations with shape [batch, {self.obs_dim}], "
                f"got {tuple(observations.shape)}"
            )
        if self.shared:
            features = self.features(observations)
            logits = self.actor(features)
            values = self.critic(features).squeeze(-1)
        else:
            logits = self.actor(observations)
            values = self.critic(observations).squeeze(-1)
        return logits, values

    def get_action_and_value(
        self,
        observations: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return sampled/provided actions, log probabilities, entropy, and values."""
        logits, values = self.forward(observations)
        distribution = Categorical(logits=logits)
        if actions is None:
            actions = distribution.sample()
        return (
            actions,
            distribution.log_prob(actions),
            distribution.entropy(),
            values,
        )

    def deterministic_actions(self, observations: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward(observations)
        return torch.argmax(logits, dim=-1)
