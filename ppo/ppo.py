"""PPO optimization update, implemented directly with PyTorch."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from .buffer import RolloutBuffer
from .config import Config
from .networks import ActorCritic


class PPOAgent:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: Config,
        device: torch.device,
    ) -> None:
        self.config = config
        self.device = device
        self.model = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_sizes=config.network.hidden_sizes,
            activation=config.network.activation,
            shared=config.network.shared,
        ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.ppo.learning_rate,
            eps=1e-5,
        )

    def get_action_and_value(self, observations: torch.Tensor, actions=None):
        return self.model.get_action_and_value(observations, actions)

    def _update_learning_rate(self, iteration: int) -> None:
        learning_rate = self.config.ppo.learning_rate
        if self.config.ppo.anneal_lr:
            progress = (iteration - 1) / max(1, self.config.num_iterations)
            learning_rate *= max(0.0, 1.0 - progress)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def update(self, buffer: RolloutBuffer, iteration: int) -> Dict[str, float]:
        """Run several epochs of clipped PPO updates over a completed rollout."""
        self._update_learning_rate(iteration)
        ppo = self.config.ppo
        batch = buffer.flatten()
        batch_size = len(buffer)

        observations = batch["observations"]
        actions = batch["actions"]
        old_logprobs = batch["logprobs"]
        old_values = batch["values"]
        old_advantages = batch["advantages"]
        returns = batch["returns"]

        if ppo.normalize_advantages:
            advantages = (old_advantages - old_advantages.mean()) / (
                old_advantages.std(unbiased=False) + 1e-8
            )
        else:
            advantages = old_advantages

        metric_names = (
            "loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
            "gradient_norm",
        )
        metric_sums = {name: 0.0 for name in metric_names}
        update_count = 0

        for _ in range(ppo.update_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, ppo.minibatch_size):
                minibatch_indices = indices[start : start + ppo.minibatch_size]
                mb_observations = observations[minibatch_indices]
                mb_actions = actions[minibatch_indices]
                mb_old_logprobs = old_logprobs[minibatch_indices]
                mb_old_values = old_values[minibatch_indices]
                mb_advantages = advantages[minibatch_indices]
                mb_returns = returns[minibatch_indices]

                _, new_logprobs, entropy, new_values = self.get_action_and_value(
                    mb_observations, mb_actions
                )
                logratio = new_logprobs - mb_old_logprobs
                ratio = logratio.exp()

                policy_loss_unclipped = -mb_advantages * ratio
                policy_loss_clipped = -mb_advantages * torch.clamp(
                    ratio, 1.0 - ppo.clip_coef, 1.0 + ppo.clip_coef
                )
                policy_loss = torch.max(
                    policy_loss_unclipped, policy_loss_clipped
                ).mean()

                if ppo.value_clip:
                    values_clipped = mb_old_values + torch.clamp(
                        new_values - mb_old_values,
                        -ppo.clip_coef,
                        ppo.clip_coef,
                    )
                    value_loss_unclipped = (new_values - mb_returns).pow(2)
                    value_loss_clipped = (values_clipped - mb_returns).pow(2)
                    value_loss = 0.5 * torch.max(
                        value_loss_unclipped, value_loss_clipped
                    ).mean()
                else:
                    value_loss = 0.5 * (new_values - mb_returns).pow(2).mean()

                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + ppo.vf_coef * value_loss
                    - ppo.entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), ppo.max_grad_norm
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clip_fraction = (
                        (ratio - 1.0).abs() > ppo.clip_coef
                    ).to(torch.float32).mean()

                values_to_sum = {
                    "loss": loss,
                    "policy_loss": policy_loss,
                    "value_loss": value_loss,
                    "entropy": entropy_mean,
                    "approx_kl": approx_kl,
                    "clip_fraction": clip_fraction,
                    "gradient_norm": gradient_norm,
                }
                for name, value in values_to_sum.items():
                    metric_sums[name] += float(value.detach().cpu())
                update_count += 1

        with torch.no_grad():
            _, predicted_values = self.model(observations)
            return_variance = returns.var(unbiased=False)
            if float(return_variance.cpu()) > 1e-8:
                explained_variance = 1.0 - (
                    (returns - predicted_values).var(unbiased=False)
                    / return_variance
                )
                explained_variance = float(explained_variance.cpu())
            else:
                explained_variance = 0.0

        metrics = {
            name: value / max(1, update_count)
            for name, value in metric_sums.items()
        }
        metrics["explained_variance"] = explained_variance
        metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
        metrics["updates"] = float(update_count)
        return metrics
