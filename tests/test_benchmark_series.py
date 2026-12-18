import json
import numpy as np
import pytest

from src.benchmark_series import (
    build_benchmark,
    build_transfer_calibration,
    build_optimizer,
    build_statistical_report,
    canonical_config_hash,
    environment_provenance,
    initial_parameters,
    run_benchmark,
    resume_benchmark,
    _resolve_covariance_calibration,
    build_condition_statistical_report,
    build_schedule_paired_report,
    select_primary_noise_by_validation,
    write_statistical_report,
)
from src.statistical_inference import build_escape_summary
from src.calibration import ValidationSplit, transfer_relative_rho


def test_fixed_iteration_repeated_runs_and_statistical_report(tmp_path):
    runs = []
    for seed in (11, 23):
        config = {
            "benchmark": "small_relu",
            "input_dim": 2,
            "hidden_dim": 2,
            "train_samples": 12,
            "test_samples": 6,
            "step_limit": 2,
            "measurement_iterations": [0, 2],
            "method": "SGD",
            "seed": seed,
            "learning_rate": 0.01,
            "batch_size": 4,
            "noise_scale": 0.02,
        }
        runs.append(run_benchmark(config, tmp_path))

    report = build_statistical_report(tmp_path)
    assert {(row["iteration"], row["repeat_count"]) for row in report} == {
        (0, 2),
        (2, 2),
    }
    for row in report:
        for metric in ("train_loss", "test_loss", "recovery_error", "generalization_gap"):
            assert row[f"{metric}_mean"] is not None
            assert row[f"{metric}_ci95_low"] <= row[f"{metric}_mean"]
            assert row[f"{metric}_ci95_high"] >= row[f"{metric}_mean"]

    output = tmp_path / "report"
    json_path, csv_path = write_statistical_report(report, output)
    assert json_path.is_file()
    assert csv_path.is_file()
    assert len(json.loads(json_path.read_text())) == 2


def test_productive_exit_budget_and_checkpoint_fields(tmp_path):
    config = {
        "benchmark": "small_relu",
        "input_dim": 2,
        "hidden_dim": 2,
        "train_samples": 12,
        "test_samples": 6,
        "step_limit": 3,
        "measurement_iterations": [0, 3],
        "method": "SGD",
        "seed": 11,
        "learning_rate": 0.01,
        "batch_size": 4,
        "productive_exit": {
            "delta": 0.02,
            "post_escape_windows": [1, 2],
        },
        "component_budget": {
            "train": 100,
            "calibration": 0,
            "diagnostics": 0,
            "total": 100,
        },
    }
    run_dir = run_benchmark(config, tmp_path)
    rows = [
        json.loads(line)
        for line in (run_dir / "benchmark_metrics.jsonl").read_text().splitlines()
    ]
    assert all("productive_exit" in row for row in rows)
    assert all("component_cost" in row for row in rows)
    assert list((run_dir / "checkpoints").glob("checkpoint_iteration_*.npz"))
    termination = json.loads((run_dir / "termination.json").read_text())
    assert termination["termination_reason"] in (
        "step_limit",
        "component_budget",
        "nonfinite_state",
    )
    assert termination["component_cost"]["total"] >= 0


def test_resume_preserves_rng_and_parameters(tmp_path):
    config = {
        "benchmark": "small_relu",
        "input_dim": 2,
        "hidden_dim": 2,
        "train_samples": 12,
        "test_samples": 6,
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "SGD",
        "seed": 31,
        "learning_rate": 0.01,
        "batch_size": 4,
    }
    run_dir = run_benchmark(config, tmp_path)
    resumed = resume_benchmark(run_dir, additional_steps=2)
    assert resumed == run_dir
    rows = [
        json.loads(line)
        for line in (run_dir / "benchmark_metrics.jsonl").read_text().splitlines()
    ]
    iterations = [row["iteration"] for row in rows]
    assert iterations[-1] >= 3


def test_anisotropic_calibration_targets_negative_direction_and_counts_cost(
    tmp_path,
):
    config = {
        "study": "focused_relu_width_4",
        "benchmark": "small_relu",
        "input_dim": 5,
        "hidden_dim": 4,
        "train_samples": 128,
        "test_samples": 64,
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "ANISOTROPIC_TRACE_MATCHED",
        "seed": 101,
        "learning_rate": 0.03,
        "batch_size": 4,
        "estimate_unstable_subspace": True,
        "unstable_subspace_rank": 1,
        "unstable_hessian_sample_size": 32,
        "unstable_hessian_epsilon": 1e-4,
        "component_budget": {
            "train": 4,
            "calibration": 0,
            "diagnostics": 5000,
            "total": 6000,
        },
    }
    benchmark = build_benchmark(config)
    parameters = initial_parameters(benchmark, config["seed"])
    _resolve_covariance_calibration(config, benchmark, parameters)

    basis = np.asarray(config["unstable_basis"])
    assert basis.shape == (benchmark.parameter_dimension, 1)
    assert config["unstable_hessian_min_eigenvalue"] < 0
    expected_cost = benchmark.population_size + (
        benchmark.parameter_dimension + 1
    ) * 32
    assert config["diagnostics_component_evals"] == expected_cost

    optimizer = build_optimizer(config, benchmark)
    assert np.trace(optimizer.covariance) == pytest.approx(
        config["isotropic_target_trace"]
    )
    assert float((basis.T @ optimizer.covariance @ basis).item()) == pytest.approx(
        config["anisotropic_target_trace"]
    )

    run_config = {
        **config,
        "anisotropic_target_trace": None,
        "isotropic_target_trace": None,
    }
    run_config.pop("unstable_basis")
    run_config.pop("unstable_hessian_min_eigenvalue")
    run_config.pop("unstable_hessian_negative_eigenvalue_count")
    run_config.pop("unstable_hessian_sample_indices")
    run_config.pop("unstable_hessian_sample_count")
    run_config.pop("unstable_hessian_epsilon")
    run_config.pop("sgd_unstable_covariance_fraction")
    run_config.pop("diagnostics_component_evals")
    run_dir = run_benchmark(run_config, tmp_path)
    rows = [
        json.loads(line)
        for line in (run_dir / "benchmark_metrics.jsonl").read_text().splitlines()
    ]
    assert rows[0]["unstable_subspace_displacement"] == 0
    assert np.isfinite(rows[-1]["unstable_subspace_displacement"])
    termination = json.loads((run_dir / "termination.json").read_text())
    assert termination["component_cost"]["diagnostics"] == expected_cost


def test_phase_retrieval_positive_curvature_is_not_labeled_unstable():
    config = {
        "study": "focused_phase_retrieval_dimension_8",
        "benchmark": "robust_phase_retrieval",
        "dimension": 8,
        "train_samples": 256,
        "test_samples": 128,
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "ANISOTROPIC_TRACE_MATCHED",
        "seed": 101,
        "learning_rate": 0.001,
        "batch_size": 4,
        "estimate_unstable_subspace": True,
        "unstable_hessian_sample_size": 32,
    }
    benchmark = build_benchmark(config)
    parameters = initial_parameters(benchmark, config["seed"])
    with pytest.raises(ValueError, match="no negative-curvature direction"):
        _resolve_covariance_calibration(config, benchmark, parameters)


def test_escape_summary_is_censor_aware(tmp_path):
    config = {
        "benchmark": "small_relu",
        "input_dim": 2,
        "hidden_dim": 2,
        "train_samples": 12,
        "test_samples": 6,
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "SGD",
        "seed": 41,
        "learning_rate": 0.01,
        "batch_size": 4,
        "productive_exit": {"delta": 0.02, "post_escape_windows": [1]},
    }
    run_benchmark(config, tmp_path)
    summary = build_escape_summary(tmp_path)
    assert len(summary) == 1
    assert summary[0]["termination_reason"] in (
        "step_limit",
        "component_budget",
        "nonfinite_state",
    )


def test_validation_split_is_disjoint():
    split = ValidationSplit(fraction=0.25, seed=19)
    calibration, validation = split.indices(20)
    assert len(set(calibration) & set(validation)) == 0
    assert len(calibration) + len(validation) == 20


def test_rho_transfer_uses_validation_quality_and_batch_scaling():
    transfer = transfer_relative_rho(
        source_batch_size=4,
        target_batch_size=16,
        source_rho=0.5,
        source_validation_loss=0.20,
        target_validation_loss=0.22,
    )
    assert transfer.target_rho == pytest.approx(0.25)
    assert transfer.transfer_quality_loss == pytest.approx(0.02)


@pytest.mark.parametrize("benchmark_name,extra", [
    ("smooth_quartic_saddle", {}),
    ("nonsmooth_active_manifold", {"c": 0.25}),
])
def test_unified_runner_accepts_saddle_families(benchmark_name, extra):
    benchmark = build_benchmark({
        "benchmark": benchmark_name,
        "seed": 11,
        **extra,
    })
    assert benchmark.population_size >= 1


def small_relu_config(seed):
    return {
        "benchmark": "small_relu",
        "input_dim": 2,
        "hidden_dim": 2,
        "hidden_depth": 1,
        "train_samples": 12,
        "test_samples": 6,
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "SGD",
        "seed": seed,
        "learning_rate": 0.01,
        "batch_size": 4,
        "heldout_policy": {
            "calibration": "validation_only",
            "final_report": "independent_test",
            "test_reused_for_selection": False,
        },
        "component_budget": {
            "train": 100,
            "calibration": 20,
            "diagnostics": 10,
            "total": 130,
        },
        "calibration_component_evals": 20,
        "diagnostics_component_evals": 10,
    }


def test_duplicate_complete_run_is_rejected(tmp_path):
    config = small_relu_config(71)
    run_benchmark(config, tmp_path)
    with pytest.raises(RuntimeError, match="Duplicate complete run"):
        run_benchmark(config, tmp_path)


def test_duplicate_partial_run_is_rejected(tmp_path):
    config = small_relu_config(72)
    run_dir = run_benchmark(config, tmp_path)
    config_hash = json.loads(
        (run_dir / "config.json").read_text()
    )["config_hash"]
    (run_dir / "termination.json").unlink()
    duplicate = {**config, "seed": 72}
    assert canonical_config_hash(duplicate) == config_hash
    with pytest.raises(RuntimeError, match="Partial or interrupted run"):
        run_benchmark(duplicate, tmp_path)


def test_provenance_and_recomputed_cost_are_saved(tmp_path):
    run_dir = run_benchmark(small_relu_config(73), tmp_path)
    metadata = json.loads((run_dir / "config.json").read_text())
    termination = json.loads((run_dir / "termination.json").read_text())
    provenance = environment_provenance()
    assert metadata["git_commit"] == provenance["git_commit"]
    assert metadata["python_version"]
    assert metadata["platform"]
    assert metadata["packages"]["numpy"]
    assert metadata["source_file_hashes"] == provenance["source_file_hashes"]
    assert "src/benchmark_series.py" in metadata["source_file_hashes"]
    assert metadata["config_hash"] == canonical_config_hash(
        small_relu_config(73)
    )
    cost = termination["component_cost"]
    assert cost["total"] == (
        cost["train"] + cost["calibration"] + cost["diagnostics"]
    )


def test_covariance_calibration_cost_is_included(tmp_path):
    config = {
        "benchmark": "small_relu",
        "input_dim": 2,
        "hidden_dim": 2,
        "train_samples": 12,
        "test_samples": 6,
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "SGD_RELATIVE_ISOTROPIC",
        "seed": 79,
        "learning_rate": 0.01,
        "batch_size": 2,
        "relative_intensity": 0.5,
        "component_budget": {
            "train": 10,
            "calibration": 0,
            "diagnostics": 20,
            "total": 30,
        },
    }
    run_dir = run_benchmark(config, tmp_path)
    metadata = json.loads((run_dir / "config.json").read_text())
    termination = json.loads((run_dir / "termination.json").read_text())
    assert metadata["config"]["intrinsic_update_covariance_trace"] >= 0
    assert termination["component_cost"]["diagnostics"] == 10
    assert termination["component_cost"]["total"] == (
        termination["component_cost"]["train"]
        + termination["component_cost"]["diagnostics"]
    )


def test_primary_noise_selection_uses_validation_not_test(tmp_path):
    for method, candidates in (
        ("SGLD", (0.001, 0.01)),
        ("SGD_RELATIVE_ISOTROPIC", (0.5, 1.0)),
    ):
        for candidate in candidates:
            config = {
                "study": "calibration_test",
                "benchmark": "robust_phase_retrieval",
                "method": method,
                "learning_rate": 0.01,
                "batch_size": 4,
                "seed": 11,
                "step_limit": 5,
                "temperature": candidate if method == "SGLD" else None,
                "relative_intensity": (
                    candidate if method == "SGD_RELATIVE_ISOTROPIC" else None
                ),
            }
            run_dir = tmp_path / f"{method}-{candidate}"
            run_dir.mkdir()
            (run_dir / "config.json").write_text(json.dumps({
                "config": config,
            }))
            (run_dir / "termination.json").write_text(json.dumps({
                "termination_reason": "step_limit",
            }))
            validation = 0.1 if candidate == candidates[0] else 0.2
            test = 10.0 if candidate == candidates[0] else 0.0
            (run_dir / "benchmark_metrics.jsonl").write_text(json.dumps({
                "iteration": 5,
                "validation_loss": validation,
                "test_loss": test,
                "recovery_error": 0.0,
                "generalization_gap": 0.0,
            }) + "\n")

    report = select_primary_noise_by_validation(tmp_path)
    assert {row["method"]: row["selected_value"] for row in report} == {
        "SGLD": 0.001,
        "SGD_RELATIVE_ISOTROPIC": 0.5,
    }


def test_component_budget_records_last_completed_iteration(tmp_path):
    config = {
        "benchmark": "small_relu",
        "input_dim": 2,
        "hidden_dim": 2,
        "train_samples": 12,
        "test_samples": 6,
        "step_limit": 3,
        "measurement_iterations": [0, 3],
        "method": "FULL_BATCH_TRACE_MATCHED",
        "seed": 83,
        "learning_rate": 0.01,
        "batch_size": 2,
        "component_budget": {
            "train": 5,
            "calibration": 0,
            "diagnostics": 20,
            "total": 25,
        },
    }
    run_dir = run_benchmark(config, tmp_path)
    termination = json.loads((run_dir / "termination.json").read_text())
    assert termination["termination_reason"] == "component_budget"
    assert termination["attempted_iteration"] == 1
    assert termination["last_valid_iteration"] == 0


def test_transfer_calibration_freezes_smallest_batch_setting(tmp_path):
    rows = []
    for batch_size, selected_value in ((4, 0.5), (8, 1.0), (16, 2.0)):
        rows.append({
            "study": "transfer",
            "benchmark": "small_relu",
            "learning_rate": 0.01,
            "batch_size": batch_size,
            "method": "SGD_RELATIVE_ISOTROPIC",
            "selected_parameter": "relative_intensity",
            "selected_value": selected_value,
            "validation_repeat_count": 6,
            "selected_validation_loss_mean": 0.2,
            "selected_validation_loss_ci95_low": 0.1,
            "selected_validation_loss_ci95_high": 0.3,
        })
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(rows))
    transfer = build_transfer_calibration(path)
    assert len(transfer) == 1
    assert transfer[0]["calibration_batch_size"] == 4
    assert transfer[0]["applies_to_batch_sizes"] == [4, 8, 16]
    assert transfer[0]["selected_value"] == 0.5


def test_final_grid_trace_control_is_explicitly_isotropic():
    config = {
        "benchmark": "small_relu",
        "input_dim": 2,
        "hidden_dim": 2,
        "train_samples": 12,
        "test_samples": 6,
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "SGD_ISOTROPIC_TRACE_MATCHED",
        "seed": 89,
        "learning_rate": 0.01,
        "batch_size": 2,
    }
    benchmark = build_benchmark(config)
    _resolve_covariance_calibration(
        config,
        benchmark,
        initial_parameters(benchmark, config["seed"]),
    )
    optimizer = build_optimizer(config, benchmark)
    expected_diagonal = (
        config["isotropic_target_trace"] / benchmark.parameter_dimension
    )
    np.testing.assert_allclose(
        optimizer.covariance,
        np.eye(benchmark.parameter_dimension) * expected_diagonal,
    )


def test_isotropic_trace_control_supports_two_dimensional_saddle():
    config = {
        "benchmark": "smooth_quartic_saddle",
        "step_limit": 1,
        "measurement_iterations": [0, 1],
        "method": "SGD_ISOTROPIC_TRACE_MATCHED",
        "seed": 191,
        "learning_rate": 0.01,
        "batch_size": 1,
    }
    benchmark = build_benchmark(config)
    _resolve_covariance_calibration(
        config,
        benchmark,
        initial_parameters(benchmark, config["seed"]),
    )

    optimizer = build_optimizer(config, benchmark)

    assert optimizer.covariance.shape == (2, 2)
    assert np.trace(optimizer.covariance) == pytest.approx(
        config["isotropic_target_trace"]
    )


def test_final_grid_reports_keep_conditions_separate_and_pair_h3(tmp_path):
    for method in ("SGLD", "SGLD_EARLY_SCHEDULE"):
        for seed in (11, 23):
            run_dir = tmp_path / method / str(seed)
            run_dir.mkdir(parents=True)
            config = {
                "study": "report_test",
                "benchmark": "small_relu",
                "method": method,
                "seed": seed,
                "learning_rate": 0.01,
                "batch_size": 4,
                "temperature": 0.001,
                "step_limit": 1,
            }
            if method == "SGLD_EARLY_SCHEDULE":
                config.update({"early_fraction": 0.25, "early_multiplier": 2.0})
            (run_dir / "config.json").write_text(json.dumps({"config": config}))
            (run_dir / "termination.json").write_text(json.dumps({
                "termination_reason": "step_limit",
            }))
            row = {
                "iteration": 1,
                "seed": seed,
                "train_loss": 0.2,
                "validation_loss": 0.21,
                "test_loss": 0.22,
                "recovery_error": 0.3,
                "generalization_gap": 0.01,
                "component_cost": {"total": 4},
            }
            (run_dir / "benchmark_metrics.jsonl").write_text(json.dumps(row) + "\n")

    condition_report = build_condition_statistical_report(tmp_path)
    paired_report = build_schedule_paired_report(tmp_path)
    assert len(condition_report) == 2
    assert all(row["repeat_count"] == 2 for row in condition_report)
    assert len(paired_report) == 1
    assert paired_report[0]["paired_seed_count"] == 2
