import numpy as np

from src.phase_retrieval import RobustPhaseRetrievalBenchmark


def test_phase_retrieval_generation_metrics_and_sign_ambiguity():
    benchmark = RobustPhaseRetrievalBenchmark(
        dimension=5,
        train_samples=40,
        test_samples=20,
        seed=19,
        noise_scale=0.02,
        outlier_fraction=0.2,
        outlier_scale=0.5,
        huber_delta=0.1,
    )
    true = benchmark.data.true_signal
    assert benchmark.population_size < 40
    assert benchmark.objective(true, split="train") >= 0
    assert benchmark.objective(true, split="test") >= 0
    assert benchmark.recovery_error(true) == 0
    assert benchmark.recovery_error(-true) == 0
    metrics = benchmark.evaluation(true)
    assert set(metrics) == {
        "train_loss", "validation_loss", "test_loss", "generalization_gap", "recovery_error"
    }
    assert metrics["recovery_error"] == 0


def test_phase_retrieval_subgradient_matches_finite_differences():
    benchmark = RobustPhaseRetrievalBenchmark(
        dimension=4,
        train_samples=30,
        test_samples=10,
        seed=7,
    )
    x = np.array([0.3, -0.2, 0.1, 0.4])
    gradient = benchmark.subgradient(x)
    h = 1e-6
    numerical = np.array([
        (
            benchmark.objective(x + h * np.eye(4)[axis], split="train")
            - benchmark.objective(x - h * np.eye(4)[axis], split="train")
        ) / (2 * h)
        for axis in range(4)
    ])
    np.testing.assert_allclose(gradient, numerical, atol=2e-7, rtol=2e-7)


def test_phase_retrieval_is_compatible_with_sgd_oracle():
    benchmark = RobustPhaseRetrievalBenchmark(
        dimension=3,
        train_samples=12,
        test_samples=6,
        seed=5,
    )
    x = np.array([0.1, 0.2, -0.3])
    rng = np.random.default_rng(3)
    result = benchmark.evaluate(x, batch_size=4, rng=rng)
    assert result.component_evals == 4
    assert result.gradient.shape == x.shape
    covariance = benchmark.gradient_covariance(x, 4)
    np.testing.assert_allclose(covariance, covariance.T)
    assert benchmark.gradient_covariance_trace(x, 4) >= 0
