import torch

from ppo.buffer import RolloutBuffer


def _fill_buffer(buffer, rewards, values, terminated, truncated):
    for step in range(buffer.num_steps):
        buffer.add(
            step=step,
            observations=torch.zeros(buffer.num_envs, buffer.obs_dim),
            next_observations=torch.zeros(buffer.num_envs, buffer.obs_dim),
            actions=torch.zeros(buffer.num_envs, dtype=torch.long),
            rewards=torch.tensor([rewards[step]]),
            terminated=torch.tensor([terminated[step]]),
            truncated=torch.tensor([truncated[step]]),
            logprobs=torch.zeros(buffer.num_envs),
            values=torch.tensor([values[step]]),
        )


def test_gae_bootstraps_truncation_but_not_termination():
    gamma = 0.9
    gae_lambda = 0.8

    truncated_buffer = RolloutBuffer(num_envs=1, num_steps=3, obs_dim=1)
    _fill_buffer(
        truncated_buffer,
        rewards=[1.0, 1.0, 1.0],
        values=[0.5, 0.7, 0.2],
        terminated=[False, False, False],
        truncated=[False, True, False],
    )
    truncated_buffer.compute_gae(
        next_values=torch.tensor([[2.0], [3.0], [4.0]]),
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    # delta = [2.3, 3.0, 4.4]. The truncation bootstraps 3.0 but
    # prevents the recursion from entering the following episode.
    assert torch.allclose(
        truncated_buffer.advantages[:, 0], torch.tensor([4.46, 3.0, 4.4])
    )
    assert torch.allclose(
        truncated_buffer.returns[:, 0], torch.tensor([4.96, 3.7, 4.6])
    )

    terminated_buffer = RolloutBuffer(num_envs=1, num_steps=3, obs_dim=1)
    _fill_buffer(
        terminated_buffer,
        rewards=[1.0, 1.0, 1.0],
        values=[0.5, 0.7, 0.2],
        terminated=[False, True, False],
        truncated=[False, False, False],
    )
    terminated_buffer.compute_gae(
        next_values=torch.tensor([[2.0], [99.0], [4.0]]),
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    # The large successor value at the termination must be masked out.
    assert torch.allclose(
        terminated_buffer.advantages[:, 0], torch.tensor([2.516, 0.3, 4.4])
    )


def test_flatten_has_one_consistent_batch_dimension():
    buffer = RolloutBuffer(num_envs=2, num_steps=3, obs_dim=4)
    batch = buffer.flatten()
    assert len(buffer) == 6
    assert batch["observations"].shape == (6, 4)
    for key in ("actions", "logprobs", "rewards", "values", "advantages", "returns"):
        assert batch[key].shape == (6,)
