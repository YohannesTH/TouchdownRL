import torch

from ppo.networks import ActorCritic


def test_actor_critic_shapes_and_action_distribution():
    torch.manual_seed(0)
    model = ActorCritic(obs_dim=8, action_dim=4, hidden_sizes=[16, 16])
    observations = torch.randn(5, 8)
    logits, values = model(observations)
    assert logits.shape == (5, 4)
    assert values.shape == (5,)

    actions, logprobs, entropy, values = model.get_action_and_value(observations)
    assert actions.shape == (5,)
    assert logprobs.shape == (5,)
    assert entropy.shape == (5,)
    assert values.shape == (5,)
    assert torch.all((actions >= 0) & (actions < 4))
    probabilities = torch.distributions.Categorical(logits=logits).probs
    assert torch.allclose(probabilities.sum(dim=-1), torch.ones(5))

    provided_actions = torch.tensor([0, 1, 2, 3, 0])
    _, provided_logprobs, _, _ = model.get_action_and_value(
        observations, provided_actions
    )
    assert provided_logprobs.shape == (5,)
    assert model.deterministic_actions(observations).shape == (5,)


def test_shared_actor_critic_trunk():
    model = ActorCritic(obs_dim=8, action_dim=4, hidden_sizes=[16, 16], shared=True)
    observations = torch.randn(5, 8)
    logits, values = model(observations)
    assert logits.shape == (5, 4)
    assert values.shape == (5,)
    assert any(name.startswith("features.") for name, _ in model.named_parameters())
    actions, logprobs, entropy, values = model.get_action_and_value(observations)
    assert actions.shape == (5,)
    assert logprobs.shape == (5,)
    assert entropy.shape == (5,)
    assert values.shape == (5,)
