import numpy as np

from src.relu_benchmark import SmallReLUBenchmark
from src.ablation_runner import ablation_config
from src.hypothesis_pairs import (
    h3_schedule_comparison,
    h4_anisotropic_comparison,
    h5_rho_transfer_comparison,
)
from src.hypothesis_pairs import build_hypothesis_report


def test_deep_relu_depth_two_forward_and_gradient():
    benchmark = SmallReLUBenchmark(
        input_dim=3,
        hidden_dim=4,
        hidden_depth=2,
        train_samples=24,
        test_samples=12,
        seed=17,
    )
    parameters = np.zeros(benchmark.parameter_dimension)
    prediction = benchmark.predict(parameters, benchmark.data.test_x)
    assert prediction.shape == (12,)
    loss, gradient = benchmark.component_loss_and_gradient(parameters, 0)
    assert np.isfinite(loss)
    assert gradient.shape == parameters.shape


def test_ablation_runner_builds_executable_configs():
    hidden = ablation_config("relu_depth", 2, 11)
    assert hidden["hidden_depth"] == 2
    assert hidden["step_limit"] == 25
    dimension = ablation_config("phase_retrieval_dimension", 16, 23)
    assert dimension["dimension"] == 16
    assert dimension["benchmark"] == "robust_phase_retrieval"


def test_hypothesis_pair_helpers_cover_h3_h4_h5():
    h3 = h3_schedule_comparison({11: 0.20}, {11: 0.18})
    h4 = h4_anisotropic_comparison({11: 0.30}, {11: 0.25})
    h5 = h5_rho_transfer_comparison({11: 0.20}, {11: 0.18})
    assert h3.hypothesis == "H3_equal_energy_schedule"
    assert h4.hypothesis == "H4_trace_matched_anisotropic"
    assert h5.hypothesis == "H5_rho_transfer"
    assert h3.pair_count == h4.pair_count == h5.pair_count == 1


def test_hypothesis_report_returns_empty_without_runs(tmp_path):
    assert build_hypothesis_report(tmp_path) == []
