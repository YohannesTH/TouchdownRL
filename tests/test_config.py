import pytest

from ppo.config import Config


def test_default_config_has_consistent_rollout_shape():
    config = Config.from_yaml("config.yaml")
    assert config.env.id == "LunarLander-v3"
    assert config.rollout_batch_size == 1024
    assert config.num_iterations == 1024
    assert config.rollout_batch_size % config.ppo.minibatch_size == 0


def test_invalid_rollout_size_is_rejected():
    data = Config.from_yaml("config.yaml").to_dict()
    data["ppo"]["total_timesteps"] = 1000
    with pytest.raises(ValueError, match="divisible"):
        Config.from_dict(data)
