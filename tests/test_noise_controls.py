import numpy as np
import pytest

from src.optimizers import (
    AnisotropicTraceMatchedNoise,
    PiecewiseTemperatureSchedule,
    SGDRelativeIsotropicNoise,
    SGLD,
)
from src.optimizers import unstable_direction_covariance
from src.optimizers import FiniteSumOracle


def test_equal_energy_piecewise_schedule():
    schedule = PiecewiseTemperatureSchedule.for_equal_average_temperature(
        horizon=100,
        early_fraction=0.25,
        early_multiplier=2,
    )
    average = np.mean([schedule(step) for step in range(100)])
    assert average == pytest.approx(1.0)
    assert schedule(10) == 2
    assert schedule(50) == pytest.approx((100 - 25 * 2) / 75)


def test_sgld_piecewise_schedule_changes_expected_energy():
    oracle = FiniteSumOracle(2, lambda x, i: np.array([0.1, -0.2]))
    schedule = PiecewiseTemperatureSchedule(
        horizon=10,
        early_fraction=0.5,
        early_multiplier=2,
        late_multiplier=0,
    )
    optimizer = SGLD(
        temperature=0.01,
        learning_rate=0.1,
        batch_size=1,
        seed=5,
        temperature_schedule=schedule,
    )
    first = optimizer.step(np.zeros(2), oracle)
    assert first.expected_added_energy == pytest.approx(0.008)
    late_optimizer = SGLD(
        temperature=0.01,
        learning_rate=0.1,
        batch_size=1,
        seed=5,
        temperature_schedule=PiecewiseTemperatureSchedule(
            horizon=10,
            early_fraction=0.5,
            early_multiplier=0,
            late_multiplier=2,
        ),
    )
    for _ in range(5):
        late_optimizer.step(np.zeros(2), oracle)
    late = late_optimizer.step(np.zeros(2), oracle)
    assert late.expected_added_energy == pytest.approx(0.008)


def test_relative_isotropic_noise_and_anisotropic_control():
    oracle = FiniteSumOracle(2, lambda x, i: np.asarray(x))
    relative = SGDRelativeIsotropicNoise(
        learning_rate=0.1,
        batch_size=1,
        seed=3,
        relative_intensity=0.5,
        intrinsic_update_covariance_trace=0.04,
        dimension=2,
    )
    relative_step = relative.step(np.zeros(2), oracle)
    assert relative_step.expected_added_energy == pytest.approx(0.02)

    anisotropic = AnisotropicTraceMatchedNoise(
        learning_rate=0.1,
        batch_size=1,
        seed=4,
        covariance=np.diag([0.03, 0.01]),
    )
    anisotropic_step = anisotropic.step(np.zeros(2), oracle)
    assert anisotropic_step.expected_added_energy == pytest.approx(0.04)


def test_unstable_direction_covariance_is_orthonormal_trace_matched():
    covariance = unstable_direction_covariance(
        ambient_covariance=np.diag([0.2, 0.8]),
        unstable_basis=np.array([[1.0], [0.0]]),
        target_trace=0.04,
    )
    np.testing.assert_allclose(covariance, np.diag([0.04, 0.0]))
