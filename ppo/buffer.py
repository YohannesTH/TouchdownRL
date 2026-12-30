"""Fixed-size vectorized rollout storage and generalized advantage estimation."""

from __future__ import annotations

from typing import Dict, Union

import torch


class RolloutBuffer:
    """Store transitions from ``num_steps`` steps of ``num_envs`` environments.

    ``next_observations`` contains the actual successor observation. For an
    auto-resetting vector environment, the caller replaces a done transition's
    successor with Gymnasium's final observation when one is available. This
    lets the GAE calculation bootstrap value-function estimates after time-limit
    truncations without crossing into the next episode.
    """

    def __init__(
        self,
        num_envs: int,
        num_steps: int,
        obs_dim: int,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        if num_envs < 1 or num_steps < 1 or obs_dim < 1:
            raise ValueError("num_envs, num_steps, and obs_dim must be positive")
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.obs_dim = obs_dim
        self.device = torch.device(device)
        shape = (num_steps, num_envs)

        self.observations = torch.zeros(
            (*shape, obs_dim), dtype=torch.float32, device=self.device
        )
        self.next_observations = torch.zeros_like(self.observations)
        self.actions = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.logprobs = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.values = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.terminated = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.truncated = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.advantages = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.returns = torch.zeros(shape, dtype=torch.float32, device=self.device)

    @property
    def dones(self) -> torch.Tensor:
        return self.terminated | self.truncated

    def _as_tensor(self, value, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(value, dtype=dtype, device=self.device).detach()

    def add(
        self,
        step: int,
        observations,
        next_observations,
        actions,
        rewards,
        terminated,
        truncated,
        logprobs,
        values,
    ) -> None:
        if not 0 <= step < self.num_steps:
            raise IndexError(f"Rollout step {step} is out of range")
        self.observations[step].copy_(
            self._as_tensor(observations, torch.float32)
        )
        self.next_observations[step].copy_(
            self._as_tensor(next_observations, torch.float32)
        )
        self.actions[step].copy_(self._as_tensor(actions, torch.long))
        self.logprobs[step].copy_(self._as_tensor(logprobs, torch.float32))
        self.rewards[step].copy_(self._as_tensor(rewards, torch.float32))
        self.values[step].copy_(self._as_tensor(values, torch.float32))
        self.terminated[step].copy_(self._as_tensor(terminated, torch.bool))
        self.truncated[step].copy_(self._as_tensor(truncated, torch.bool))

    def compute_gae(
        self,
        next_values,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute GAE using values of the stored successor observations.

        A termination has zero bootstrap value. A truncation bootstraps the
        value of its final observation, while the recursion still stops at the
        episode boundary. Non-done transitions use their ordinary successor
        value and continue the recursion.
        """
        next_values = self._as_tensor(next_values, torch.float32)
        expected_shape = (self.num_steps, self.num_envs)
        if tuple(next_values.shape) != expected_shape:
            raise ValueError(
                f"Expected next_values with shape {expected_shape}, "
                f"got {tuple(next_values.shape)}"
            )

        advantages = torch.zeros_like(self.rewards)
        last_gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        not_terminated = (~self.terminated).to(torch.float32)
        not_done = (~self.dones).to(torch.float32)

        for step in reversed(range(self.num_steps)):
            delta = (
                self.rewards[step]
                + gamma * next_values[step] * not_terminated[step]
                - self.values[step]
            )
            last_gae = (
                delta
                + gamma * gae_lambda * not_done[step] * last_gae
            )
            advantages[step] = last_gae

        self.advantages.copy_(advantages)
        self.returns.copy_(advantages + self.values)

    def flatten(self) -> Dict[str, torch.Tensor]:
        """Return a consistent flattened view of all stored tensors."""
        batch_size = self.num_steps * self.num_envs
        return {
            "observations": self.observations.reshape(batch_size, self.obs_dim),
            "actions": self.actions.reshape(batch_size),
            "logprobs": self.logprobs.reshape(batch_size),
            "rewards": self.rewards.reshape(batch_size),
            "values": self.values.reshape(batch_size),
            "advantages": self.advantages.reshape(batch_size),
            "returns": self.returns.reshape(batch_size),
            "terminated": self.terminated.reshape(batch_size),
            "truncated": self.truncated.reshape(batch_size),
        }

    def __len__(self) -> int:
        return self.num_steps * self.num_envs
