import random

import numpy as np
import pytest
import torch

from ppo.utils import (
    capture_rng_state,
    extract_final_observations,
    restore_rng_state,
    seed_everything,
)


def test_rng_state_round_trip():
    seed_everything(123)
    state = capture_rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(1).item())
    restore_rng_state(state)
    actual = (random.random(), np.random.rand(), torch.rand(1).item())
    assert actual == expected


@pytest.mark.parametrize("info_key", ["final_obs", "final_observation"])
def test_final_observations_replace_only_done_auto_resets(info_key):
    next_observations = np.array([[1.0, 2.0], [3.0, 4.0]])
    final_observations = np.array([[9.0, 9.0], [np.nan, np.nan]])
    infos = {info_key: final_observations}
    result = extract_final_observations(
        infos, next_observations, np.array([True, False])
    )
    assert np.array_equal(result[0], np.array([9.0, 9.0]))
    assert np.array_equal(result[1], next_observations[1])
