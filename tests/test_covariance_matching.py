import numpy as np
import pytest

from src.optimizers import (
    match_sgld_to_gradient_covariance,
    sgld_temperature_for_update_trace,
)


def test_sgld_temperature_matches_exact_update_covariance_trace():
    covariance = np.diag([0.2, 0.6, 0.2])
    learning_rate = 0.05
    match = match_sgld_to_gradient_covariance(
        learning_rate=learning_rate,
        dimension=3,
        gradient_covariance=covariance,
    )
    sgld_update_covariance_trace = 2 * learning_rate * match.temperature * 3
    assert match.gradient_covariance_trace == pytest.approx(1.0)
    assert match.update_covariance_trace == pytest.approx(
        learning_rate ** 2
    )
    assert sgld_update_covariance_trace == pytest.approx(match.update_covariance_trace)


def test_target_update_trace_supports_matching_equal_noise_energy():
    temperature = sgld_temperature_for_update_trace(
        learning_rate=0.02,
        dimension=4,
        target_update_trace=0.0016,
    )
    assert 2 * 0.02 * temperature * 4 == pytest.approx(0.0016)


@pytest.mark.parametrize("covariance", [
    np.array([[1.0, 0.2], [0.2, -0.1]]),
    np.array([[1.0, 0.5], [0.0, 1.0]]),
])
def test_invalid_covariances_are_rejected(covariance):
    with pytest.raises(ValueError):
        match_sgld_to_gradient_covariance(
            learning_rate=0.01,
            dimension=2,
            gradient_covariance=covariance,
        )
