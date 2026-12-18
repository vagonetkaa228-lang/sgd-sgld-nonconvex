import pytest

from src.experiment_protocol import (
    CensorReason,
    CostBudget,
    SaddleRegion,
    classify_censor,
    validate_measurement_iterations,
)
from src.saddle_benchmark import SmoothSaddleBenchmark


def test_saddle_region_boundary_reason():
    region = SaddleRegion(tangent_boundary=0.25, transverse_boundary=0.10)
    assert region.contains(0.24, 0.09)
    assert region.boundary_reason(0.24, 0.10) == "transverse"
    assert region.boundary_reason(0.25, 0.09) == "tangent"
    assert region.boundary_reason(0.25, 0.10) == "both"


@pytest.mark.parametrize("iterations", [
    [], [2, 1], [1, 1], [-1], [101],
])
def test_invalid_measurement_iterations(iterations):
    with pytest.raises(ValueError):
        validate_measurement_iterations(iterations, step_limit=100)


def test_valid_measurement_iterations():
    assert validate_measurement_iterations([0, 25, 50, 100], step_limit=100) == [
        0, 25, 50, 100,
    ]


def test_component_budget_is_separate_by_purpose():
    budget = CostBudget(train=100, calibration=20, diagnostics=10, total=120)
    assert budget.exceeded(
        train=100, calibration=0, diagnostics=0, total=100
    )
    assert budget.exceeded(
        train=50, calibration=20, diagnostics=0, total=70
    )
    assert not budget.exceeded(
        train=99, calibration=19, diagnostics=9, total=119
    )


def test_censor_priority_and_reason():
    assert classify_censor(
        attempted_iteration=20,
        step_limit=100,
        budget_exceeded=False,
        nonfinite_state=True,
        nonfinite_objective=False,
    ) == CensorReason.NONFINITE_STATE
    assert classify_censor(
        attempted_iteration=20,
        step_limit=100,
        budget_exceeded=True,
        nonfinite_state=False,
        nonfinite_objective=False,
    ) == CensorReason.COMPONENT_BUDGET
    assert classify_censor(
        attempted_iteration=100,
        step_limit=100,
        budget_exceeded=False,
        nonfinite_state=False,
        nonfinite_objective=False,
    ) == CensorReason.STEP_LIMIT


def test_smooth_saddle_is_gradient_and_objective_consistent():
    benchmark = SmoothSaddleBenchmark()
    assert benchmark.objective((0, 0)) == 0
    assert benchmark.subgradient((0, 0)) == (0, 0)
    assert benchmark.profile_id == "smooth_quartic_saddle_v1"
