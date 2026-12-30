import torch

from ppo.buffer import RolloutBuffer
from ppo.config import Config
from ppo.ppo import PPOAgent


def test_ppo_update_runs_and_produces_finite_metrics():
    config = Config.from_dict(
        {
            "seed": 7,
            "env": {"num_envs": 2},
            "network": {"hidden_sizes": [8]},
            "ppo": {
                "total_timesteps": 16,
                "num_steps": 4,
                "minibatch_size": 4,
                "update_epochs": 1,
            },
            "train": {"torch_num_threads": 1},
        }
    )
    torch.manual_seed(7)
    agent = PPOAgent(3, 3, config, torch.device("cpu"))
    buffer = RolloutBuffer(num_envs=2, num_steps=4, obs_dim=3)
    for step in range(4):
        buffer.add(
            step=step,
            observations=torch.randn(2, 3),
            next_observations=torch.randn(2, 3),
            actions=torch.randint(0, 3, (2,)),
            rewards=torch.randn(2),
            terminated=torch.zeros(2, dtype=torch.bool),
            truncated=torch.zeros(2, dtype=torch.bool),
            logprobs=torch.randn(2),
            values=torch.randn(2),
        )
    buffer.compute_gae(torch.randn(4, 2), gamma=0.99, gae_lambda=0.95)
    before = [parameter.detach().clone() for parameter in agent.model.parameters()]
    metrics = agent.update(buffer, iteration=1)
    assert metrics["updates"] == 2.0
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, agent.model.parameters())
    )
