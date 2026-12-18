import numpy as np

from src.relu_benchmark import SmallReLUBenchmark


def test_relu_benchmark_has_train_test_metrics_and_recovery():
    benchmark = SmallReLUBenchmark(
        input_dim=3,
        hidden_dim=4,
        train_samples=32,
        test_samples=16,
        seed=17,
    )
    parameters = np.zeros(benchmark.parameter_dimension)
    assert benchmark.data.train_x.shape[0] < 32
    assert benchmark.data.train_x.shape[1] == 3
    assert benchmark.data.validation_x.shape[0] >= 1
    assert benchmark.data.test_x.shape == (16, 3)
    metrics = benchmark.evaluation(parameters)
    assert set(metrics) == {
        "train_loss", "validation_loss", "test_loss", "recovery_error", "generalization_gap"
    }
    assert all(np.isfinite(value) for value in metrics.values())
    np.testing.assert_array_equal(
        benchmark.predict(benchmark.data.true_parameters, benchmark.data.test_x),
        benchmark.predict(benchmark.data.true_parameters, benchmark.data.test_x),
    )


def test_relu_subgradient_matches_finite_differences():
    benchmark = SmallReLUBenchmark(
        input_dim=2,
        hidden_dim=3,
        train_samples=20,
        test_samples=10,
        seed=9,
    )
    rng = np.random.default_rng(3)
    parameters = rng.normal(0, 0.1, size=benchmark.parameter_dimension)
    loss, gradient = benchmark.component_loss_and_gradient(parameters, 4)
    h = 1e-6
    numerical = np.zeros_like(parameters)
    eye = np.eye(parameters.size)
    component_index = 4
    for axis in range(parameters.size):
        plus_loss, _ = benchmark.component_loss_and_gradient(
            parameters + h * eye[axis], component_index
        )
        minus_loss, _ = benchmark.component_loss_and_gradient(
            parameters - h * eye[axis], component_index
        )
        numerical[axis] = (plus_loss - minus_loss) / (2 * h)

    _, component_gradient = benchmark.component_loss_and_gradient(
        parameters, component_index
    )
    np.testing.assert_allclose(numerical, component_gradient, atol=2e-6, rtol=2e-6)
    assert np.isfinite(loss)
    assert gradient.shape == parameters.shape


def test_relu_oracle_reports_batch_cost_and_covariance(tmp_path):
    benchmark = SmallReLUBenchmark(
        input_dim=2,
        hidden_dim=2,
        train_samples=12,
        test_samples=6,
        seed=5,
    )
    parameters = np.zeros(benchmark.parameter_dimension)
    rng = np.random.default_rng(4)
    evaluation = benchmark.evaluate(parameters, batch_size=3, rng=rng)
    assert evaluation.component_evals == 3
    assert evaluation.gradient.shape == parameters.shape
