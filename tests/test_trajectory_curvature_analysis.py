import numpy as np

from src.trajectory_curvature_analysis import (
    _analysis_study,
    finite_difference_train_hessian,
)


def test_relu_width_study_names_share_the_relu_analysis_group():
    assert _analysis_study({
        "benchmark": "small_relu",
        "study": "small_relu_width_16",
    }) == "small_relu"


def test_non_relu_study_name_is_preserved():
    assert _analysis_study({
        "benchmark": "robust_phase_retrieval",
        "study": "robust_phase_retrieval",
    }) == "robust_phase_retrieval"


def test_finite_difference_hessian_recovers_quadratic_curvature():
    expected = np.array([
        [2.0, 0.5, 0.0],
        [0.5, -3.0, 0.25],
        [0.0, 0.25, 1.5],
    ])
    point = np.array([0.3, -0.2, 0.7])

    actual = finite_difference_train_hessian(
        point,
        lambda parameters, _index: expected @ parameters,
        [0, 1, 2],
        epsilon=1e-5,
    )

    np.testing.assert_allclose(actual, expected, atol=1e-8)
