"""Fixed-iteration benchmark runner and repeat-seed statistical report."""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import hashlib
import importlib.metadata
from functools import lru_cache
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

from .optimizers import (
    SGD,
    SGLD,
    AnisotropicTraceMatchedNoise,
    PiecewiseTemperatureSchedule,
    SGDRelativeIsotropicNoise,
    FullBatchTraceMatchedGD,
    unstable_direction_covariance,
)
from .optimizers import FiniteSumOracle
from .saddle_benchmark import SaddleBenchmark, SmoothSaddleBenchmark
from .experiment_protocol import FormalEscapeRegion
from .saddle_oracle import PairedSaddleOracle
from .phase_retrieval import RobustPhaseRetrievalBenchmark
from .relu_benchmark import SmallReLUBenchmark
from .statistical_inference import (
    build_escape_summary,
    build_paired_report,
    censor_summary,
    paired_bootstrap_difference,
)
from .experiment_protocol import CostBudget, ProductiveExit


METRICS = ("train_loss", "test_loss", "recovery_error", "generalization_gap")


def canonical_config_hash(config):
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def environment_provenance():
    packages = {}
    for name in ("numpy", "pandas", "matplotlib", "pytest", "PyYAML"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    root = Path(__file__).resolve().parents[1]
    source_digest = hashlib.sha256()
    source_files = sorted(
        list((root / "src").rglob("*.py"))
        + list((root / "configs").rglob("*.yaml"))
        + [root / "results" / "main_paired_series" / "main_paired_series.json"]
    )
    source_file_hashes = {}
    for path in source_files:
        if path.is_file():
            relative_path = path.relative_to(root).as_posix()
            content = path.read_bytes()
            source_digest.update(relative_path.encode("utf-8"))
            source_digest.update(content)
            source_file_hashes[relative_path] = hashlib.sha256(
                content
            ).hexdigest()
    try:
        git_dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        git_dirty = None
    return {
        "git_commit": git_commit,
        "git_worktree_dirty": git_dirty,
        "source_fingerprint": source_digest.hexdigest(),
        "source_file_hashes": source_file_hashes,
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": packages,
    }


class UnifiedSaddleBenchmark:
    """Adapter exposing smooth/nonsmooth 2-D profiles to the unified runner."""

    def __init__(self, benchmark, *, seed, population_size=4):
        self.benchmark = benchmark
        self.seed = seed
        if isinstance(benchmark, SaddleBenchmark):
            self.oracle = PairedSaddleOracle(
                benchmark,
                [(0.12, 0.05), (0.06, -0.03)],
            )
            self.population_size = self.oracle.population_size
        else:
            directions = np.array([[0.12, 0.05], [0.06, -0.03]])
            self._finite_sum = FiniteSumOracle(
                population_size,
                lambda x, index: (
                    np.asarray(benchmark.subgradient(x))
                    + (1 if index % 2 == 0 else -1) * directions[index // 2]
                ),
            )
            self.population_size = population_size

    def evaluate(self, x, batch_size, rng):
        if isinstance(self.benchmark, SaddleBenchmark):
            return self.oracle.evaluate(x, batch_size, rng)
        return self._finite_sum.evaluate(x, batch_size, rng)

    def objective(self, x, *, split="train"):
        return float(self.benchmark.objective(x))

    def gradient_covariance(self, x, batch_size):
        if isinstance(self.benchmark, SaddleBenchmark):
            return self.oracle.gradient_covariance(batch_size)
        if type(batch_size) is not int or not 1 <= batch_size <= self.population_size:
            raise ValueError("batch_size must be within the finite population")
        gradients = np.vstack([
            self._finite_sum.component_gradient(x, index)
            for index in range(self.population_size)
        ])
        centered = gradients - gradients.mean(axis=0)
        population_covariance = centered.T @ centered / self.population_size
        return (
            (self.population_size - batch_size)
            / (batch_size * (self.population_size - 1))
            * population_covariance
        )

    def evaluation(self, x):
        train_loss = float(self.benchmark.objective(x))
        test_loss = train_loss
        u, v = float(x[0]), float(x[1])
        if isinstance(self.benchmark, SaddleBenchmark):
            c = self.benchmark.c
            region = FormalEscapeRegion(
                profile="nonsmooth_active_manifold",
                tangent_boundary=0.25,
                transverse_boundary=0.10,
                objective_delta=0.02,
                strict_saddle_proxy=True,
            )
            region_status, boundary_reason = region.classify(u, v, c=c)
        else:
            region = FormalEscapeRegion(
                profile="smooth_quartic_saddle",
                tangent_boundary=0.25,
                transverse_boundary=0.10,
                objective_delta=0.02,
                strict_saddle_proxy=True,
            )
            region_status, boundary_reason = region.classify(u, v)
        if isinstance(self.benchmark, SaddleBenchmark):
            minima = self.benchmark.minima_on_manifold()
            recovery_error = min(
                np.linalg.norm(np.asarray(x) - np.asarray(point))
                for point in minima
            )
        else:
            recovery_error = float(np.linalg.norm(np.asarray(x)))
        return {
            "train_loss": train_loss,
            "validation_loss": train_loss,
            "test_loss": test_loss,
            "recovery_error": float(recovery_error),
            "generalization_gap": test_loss - train_loss,
            "region_status": region_status,
            "boundary_reason": boundary_reason,
        }


def expand_benchmark_grid(spec):
    if not isinstance(spec, dict) or set(spec) != {"common", "methods", "seeds"}:
        raise ValueError("Expected common, methods and seeds")
    common = spec["common"]
    methods = spec["methods"]
    seeds = spec["seeds"]
    if not isinstance(common, dict) or not isinstance(methods, list) or not methods:
        raise ValueError("Invalid benchmark configuration")
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected unique nonnegative integer seeds")
    return [{**common, **method, "seed": seed} for method in methods for seed in seeds]


def build_benchmark(config):
    kind = config["benchmark"]
    if kind == "smooth_quartic_saddle":
        return UnifiedSaddleBenchmark(
            SmoothSaddleBenchmark(),
            seed=config["seed"],
        )
    if kind == "nonsmooth_active_manifold":
        return UnifiedSaddleBenchmark(
            SaddleBenchmark(config["c"]),
            seed=config["seed"],
        )
    if kind == "robust_phase_retrieval":
        return RobustPhaseRetrievalBenchmark(
            dimension=config["dimension"],
            train_samples=config["train_samples"],
            test_samples=config["test_samples"],
            seed=config["seed"],
            noise_scale=config.get("noise_scale", 0.02),
            outlier_fraction=config.get("outlier_fraction", 0.10),
            outlier_scale=config.get("outlier_scale", 0.5),
            huber_delta=config.get("huber_delta", 0.10),
            validation_fraction=config.get("validation_fraction", 0.20),
        )
    if kind == "small_relu":
        return SmallReLUBenchmark(
            input_dim=config["input_dim"],
            hidden_dim=config["hidden_dim"],
            hidden_depth=config.get("hidden_depth", 1),
            train_samples=config["train_samples"],
            test_samples=config["test_samples"],
            seed=config["seed"],
            noise_scale=config.get("noise_scale", 0.05),
            outlier_fraction=config.get("outlier_fraction", 0.05),
            outlier_scale=config.get("outlier_scale", 0.5),
            huber_delta=config.get("huber_delta", 0.10),
        )
    raise ValueError("Unsupported benchmark")


def initial_parameters(benchmark, seed):
    rng = np.random.default_rng(seed)
    if isinstance(benchmark, UnifiedSaddleBenchmark):
        return np.array([0.05, 0.0], dtype=float)
    if isinstance(benchmark, SmallReLUBenchmark):
        return rng.normal(
            0,
            0.1,
            size=benchmark.parameter_dimension,
        )
    if isinstance(benchmark, RobustPhaseRetrievalBenchmark):
        point = rng.normal(size=benchmark.dimension)
        norm = np.linalg.norm(point)
        return point / norm if norm > 0 else point
    raise ValueError("Unsupported benchmark")


def build_optimizer(config, benchmark):
    method_args = {
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "seed": config["seed"],
    }
    method = config["method"]
    if method == "SGD":
        return SGD(**method_args)
    if method == "SGLD":
        return SGLD(temperature=config["temperature"], **method_args)
    if method == "SGLD_EARLY_SCHEDULE":
        schedule = PiecewiseTemperatureSchedule.for_equal_average_temperature(
            horizon=config["step_limit"],
            early_fraction=config.get("early_fraction", 0.25),
            early_multiplier=config.get("early_multiplier", 2.0),
        )
        return SGLD(
            temperature=config["temperature"],
            temperature_schedule=schedule,
            **method_args,
        )
    if method == "SGD_RELATIVE_ISOTROPIC":
        dimension = (
            benchmark.dimension
            if isinstance(benchmark, RobustPhaseRetrievalBenchmark)
            else 2 if isinstance(benchmark, UnifiedSaddleBenchmark)
            else benchmark.parameter_dimension
        )
        return SGDRelativeIsotropicNoise(
            relative_intensity=config.get("relative_intensity", 1.0),
            intrinsic_update_covariance_trace=config.get(
                "intrinsic_update_covariance_trace",
                1e-3,
            ),
            dimension=dimension,
            **method_args,
        )
    if method == "ANISOTROPIC_TRACE_MATCHED":
        dimension = (
            benchmark.dimension
            if isinstance(benchmark, RobustPhaseRetrievalBenchmark)
            else benchmark.parameter_dimension
        )
        basis = np.asarray(config["unstable_basis"], dtype=float)
        covariance = unstable_direction_covariance(
            np.eye(dimension),
            basis,
            target_trace=config["anisotropic_target_trace"],
        )
        return AnisotropicTraceMatchedNoise(
            covariance=covariance,
            **method_args,
        )
    if method == "SGD_ISOTROPIC_TRACE_MATCHED":
        dimension = (
            benchmark.dimension
            if isinstance(benchmark, RobustPhaseRetrievalBenchmark)
            else 2 if isinstance(benchmark, UnifiedSaddleBenchmark)
            else benchmark.parameter_dimension
        )
        covariance = np.eye(dimension)
        target_trace = config.get("isotropic_target_trace", 1e-3)
        covariance *= target_trace / dimension
        return AnisotropicTraceMatchedNoise(
            covariance=covariance,
            **method_args,
        )
    if method == "FULL_BATCH_TRACE_MATCHED":
        return FullBatchTraceMatchedGD(
            learning_rate=config["learning_rate"],
            population_size=benchmark.population_size,
            target_update_covariance_trace=config.get(
                "target_update_covariance_trace",
                1e-3,
            ),
            seed=config["seed"],
        )
    raise ValueError(f"unsupported method: {method}")


def _training_component_gradient(benchmark, parameters, index):
    if isinstance(benchmark, RobustPhaseRetrievalBenchmark):
        return benchmark.component_loss_and_gradient(
            parameters,
            index,
            split="train",
        )[1]
    if isinstance(benchmark, SmallReLUBenchmark):
        return benchmark.component_loss_and_gradient(parameters, index)[1]
    raise ValueError(
        "unstable-subspace calibration supports ReLU and phase retrieval only"
    )


def _estimate_unstable_subspace(config, benchmark, parameters):
    if not isinstance(
        benchmark,
        (RobustPhaseRetrievalBenchmark, SmallReLUBenchmark),
    ):
        raise ValueError(
            "unstable-subspace calibration supports ReLU and phase retrieval only"
        )
    rank = config.get("unstable_subspace_rank", 1)
    if rank != 1:
        raise ValueError("the focused unstable-subspace control requires rank one")
    sample_count = min(
        config.get("unstable_hessian_sample_size", 32),
        benchmark.population_size,
    )
    rng = np.random.default_rng(config["seed"] + 104729)
    indices = np.sort(rng.choice(
        benchmark.population_size,
        size=sample_count,
        replace=False,
    ))
    epsilon = config.get("unstable_hessian_epsilon", 1e-4)
    base_gradient = np.mean(np.vstack([
        _training_component_gradient(benchmark, parameters, int(index))
        for index in indices
    ]), axis=0)
    dimension = parameters.size
    hessian = np.empty((dimension, dimension), dtype=float)
    for column in range(dimension):
        step = epsilon * max(1.0, abs(float(parameters[column])))
        perturbed = parameters.copy()
        perturbed[column] += step
        gradient = np.mean(np.vstack([
            _training_component_gradient(benchmark, perturbed, int(index))
            for index in indices
        ]), axis=0)
        hessian[:, column] = (gradient - base_gradient) / step
    hessian = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    tolerance = config.get("unstable_curvature_tolerance", 1e-6)
    if eigenvalues[0] >= -tolerance:
        raise ValueError(
            "no negative-curvature direction found in the train-only Hessian "
            f"(minimum eigenvalue {eigenvalues[0]:.6g})"
        )
    basis = eigenvectors[:, :rank]
    return {
        "basis": basis,
        "minimum_eigenvalue": float(eigenvalues[0]),
        "negative_eigenvalue_count": int(np.count_nonzero(eigenvalues < -tolerance)),
        "sample_indices": [int(index) for index in indices],
        "sample_count": int(sample_count),
        "component_evals": int((dimension + 1) * sample_count),
    }


def _resolve_covariance_calibration(config, benchmark, parameters):
    method = config["method"]
    estimate_subspace = (
        method == "ANISOTROPIC_TRACE_MATCHED"
        or config.get("estimate_unstable_subspace", False)
    )
    if method not in {
        "SGD_RELATIVE_ISOTROPIC",
        "FULL_BATCH_TRACE_MATCHED",
        "ANISOTROPIC_TRACE_MATCHED",
        "SGD_ISOTROPIC_TRACE_MATCHED",
    } and not estimate_subspace:
        return
    covariance = benchmark.gradient_covariance(
        parameters,
        config["batch_size"],
    )
    update_trace = config["learning_rate"] ** 2 * float(np.trace(covariance))
    if method == "SGD_RELATIVE_ISOTROPIC":
        config["intrinsic_update_covariance_trace"] = update_trace
    elif method == "FULL_BATCH_TRACE_MATCHED":
        config["target_update_covariance_trace"] = update_trace
    elif method == "SGD_ISOTROPIC_TRACE_MATCHED":
        config["isotropic_target_trace"] = update_trace
        if estimate_subspace:
            config["anisotropic_target_trace"] = update_trace
    else:
        config["isotropic_target_trace"] = update_trace
        config["anisotropic_target_trace"] = update_trace
    diagnostics_cost = benchmark.population_size
    if estimate_subspace:
        estimate = _estimate_unstable_subspace(config, benchmark, parameters)
        basis = estimate["basis"]
        covariance_power = float((basis.T @ covariance @ basis).item())
        covariance_trace = float(np.trace(covariance))
        config["unstable_basis"] = basis.tolist()
        config["unstable_hessian_min_eigenvalue"] = estimate["minimum_eigenvalue"]
        config["unstable_hessian_negative_eigenvalue_count"] = (
            estimate["negative_eigenvalue_count"]
        )
        config["unstable_hessian_sample_indices"] = estimate["sample_indices"]
        config["unstable_hessian_sample_count"] = estimate["sample_count"]
        config["unstable_hessian_epsilon"] = config.get(
            "unstable_hessian_epsilon",
            1e-4,
        )
        config["sgd_unstable_covariance_fraction"] = (
            covariance_power / covariance_trace if covariance_trace > 0 else None
        )
        diagnostics_cost += estimate["component_evals"]
    config["diagnostics_component_evals"] = (
        config.get("diagnostics_component_evals", 0) + diagnostics_cost
    )


def validate_run_config(config):
    required = {
        "benchmark", "step_limit",
        "measurement_iterations", "method", "seed", "learning_rate", "batch_size",
    }
    if not required <= set(config):
        raise ValueError("Missing benchmark run setting")
    if config["benchmark"] in ("robust_phase_retrieval", "small_relu"):
        if "train_samples" not in config or "test_samples" not in config:
            raise ValueError("train/test sample sizes are required")
    if config["benchmark"] == "nonsmooth_active_manifold":
        if "c" not in config:
            raise ValueError("nonsmooth 2-D study requires c")
    if type(config["step_limit"]) is not int or config["step_limit"] < 1:
        raise ValueError("step_limit must be positive")
    iterations = config["measurement_iterations"]
    if (not isinstance(iterations, list) or not iterations
            or iterations != sorted(set(iterations))
            or any(type(k) is not int or not 0 <= k <= config["step_limit"] for k in iterations)):
        raise ValueError("measurement_iterations must be sorted unique run indices")
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("batch_size must be positive")
    if not np.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive and finite")
    supported_methods = {
        "SGD",
        "SGLD",
        "SGLD_EARLY_SCHEDULE",
        "SGD_RELATIVE_ISOTROPIC",
        "ANISOTROPIC_TRACE_MATCHED",
        "SGD_ISOTROPIC_TRACE_MATCHED",
        "FULL_BATCH_TRACE_MATCHED",
    }
    if config["method"] not in supported_methods:
        raise ValueError(f"unsupported method: {config['method']}")
    if config["method"] == "SGLD" and "temperature" not in config:
        raise ValueError("SGLD requires temperature")
    if (config["method"] == "ANISOTROPIC_TRACE_MATCHED"
            or config.get("estimate_unstable_subspace", False)):
        if config["benchmark"] not in ("robust_phase_retrieval", "small_relu"):
            raise ValueError(
                "unstable-subspace calibration supports ReLU and phase retrieval only"
            )
        sample_size = config.get("unstable_hessian_sample_size", 32)
        if type(sample_size) is not int or sample_size < 1:
            raise ValueError("unstable_hessian_sample_size must be positive")
        if config.get("unstable_subspace_rank", 1) != 1:
            raise ValueError("unstable_subspace_rank must be one")
        epsilon = config.get("unstable_hessian_epsilon", 1e-4)
        tolerance = config.get("unstable_curvature_tolerance", 1e-6)
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("unstable_hessian_epsilon must be positive and finite")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError(
                "unstable_curvature_tolerance must be finite and nonnegative"
            )
        if 0 not in iterations:
            raise ValueError(
                "unstable-subspace runs must measure iteration zero"
            )
    productive = config.get("productive_exit")
    if productive is not None:
        if not isinstance(productive, dict):
            raise ValueError("productive_exit must be a mapping")
        ProductiveExit(
            delta=productive["delta"],
            post_escape_windows=tuple(productive.get("post_escape_windows", (25, 100))),
        )
    budget = config.get("component_budget")
    if budget is not None:
        if not isinstance(budget, dict):
            raise ValueError("component_budget must be a mapping")
        CostBudget(
            train=budget.get("train"),
            calibration=budget.get("calibration"),
            diagnostics=budget.get("diagnostics"),
            total=budget.get("total"),
        )
    heldout_policy = config.get("heldout_policy")
    if heldout_policy is not None:
        if heldout_policy.get("test_reused_for_selection") is not False:
            raise ValueError("test data may not be reused for calibration or selection")


def run_benchmark(config, output_root, *, known_hashes=None):
    validate_run_config(config)
    config_hash = canonical_config_hash(config)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if known_hashes is not None:
        if config_hash in known_hashes:
            raise RuntimeError("Duplicate or partial run exists for this configuration")
    else:
        for existing in output_root.rglob("config.json"):
            try:
                existing_metadata = json.loads(existing.read_text(encoding="utf-8"))
                existing_hash = existing_metadata.get("config_hash")
                if existing_hash == config_hash:
                    termination = existing.parent / "termination.json"
                    if not termination.is_file():
                        raise RuntimeError(
                            f"Partial or interrupted run exists: {existing.parent}"
                        )
                    raise RuntimeError(
                        f"Duplicate complete run exists: {existing.parent}"
                    )
            except json.JSONDecodeError:
                continue
    benchmark = build_benchmark(config)
    if config["batch_size"] > benchmark.population_size:
        raise ValueError("batch_size exceeds benchmark population")

    parameters = initial_parameters(benchmark, config["seed"])
    initial_state = parameters.copy()
    _resolve_covariance_calibration(config, benchmark, parameters)
    optimizer = build_optimizer(config, benchmark)
    budget_config = config.get("component_budget")
    budget = CostBudget(
        train=budget_config.get("train") if budget_config else None,
        calibration=budget_config.get("calibration") if budget_config else None,
        diagnostics=budget_config.get("diagnostics") if budget_config else None,
        total=budget_config.get("total") if budget_config else None,
    )
    train_cost = int(config.get("initial_train_component_evals", 0))
    calibration_cost = int(config.get("calibration_component_evals", 0))
    diagnostics_cost = int(config.get("diagnostics_component_evals", 0))
    if budget.diagnostics is not None and diagnostics_cost > budget.diagnostics:
        raise ValueError("covariance calibration exceeds diagnostic component budget")
    if (budget.total is not None
            and calibration_cost + diagnostics_cost > budget.total):
        raise ValueError("calibration and diagnostics exceed total component budget")

    experiment_id = str(uuid4())
    run_dir = Path(output_root) / experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    provenance = environment_provenance()
    run_dir.joinpath("config.json").write_text(json.dumps({
        "schema_version": 1,
        "experiment_id": experiment_id,
        "benchmark": config["benchmark"],
        "config": config,
        "config_hash": config_hash,
        **provenance,
    }, indent=2, allow_nan=False), encoding="utf-8")
    if known_hashes is not None:
        known_hashes.add(config_hash)

    journal = run_dir / "benchmark_metrics.jsonl"
    measurement_iterations = set(config["measurement_iterations"])
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir()

    productive_rule = None
    productive_config = config.get("productive_exit")
    if productive_config is not None:
        productive_rule = ProductiveExit(
            delta=productive_config["delta"],
            post_escape_windows=tuple(
                productive_config.get("post_escape_windows", (25, 100))
            ),
        )
    initial_metrics = None
    productive_iteration = None
    post_escape = {}
    initial_metrics = benchmark.evaluation(parameters)

    def record(iteration):
        metrics = benchmark.evaluation(parameters)
        if "unstable_basis" in config:
            basis = np.asarray(config["unstable_basis"], dtype=float)
            projection = basis.T @ (parameters - initial_state)
            metrics["unstable_subspace_displacement"] = float(
                np.linalg.norm(projection)
            )
            metrics["unstable_subspace_projection"] = projection.tolist()
        total_cost = train_cost + calibration_cost + diagnostics_cost
        productive_state = None
        nonlocal productive_iteration, post_escape
        if productive_rule is not None:
            if productive_iteration is None:
                if initial_metrics is not None and productive_rule.qualifies(
                    initial_metrics["train_loss"],
                    metrics["train_loss"],
                ):
                    productive_iteration = iteration
                    productive_state = "first_detection"
            if productive_iteration is not None:
                elapsed = iteration - productive_iteration
                if elapsed in productive_rule.post_escape_windows:
                    post_escape[str(elapsed)] = {
                        "iteration": iteration,
                        "train_loss": metrics["train_loss"],
                        "test_loss": metrics["test_loss"],
                        "recovery_error": metrics["recovery_error"],
                        "generalization_gap": metrics["generalization_gap"],
                        "sustained_training_improvement":
                            metrics["train_loss"]
                            <= initial_metrics["train_loss"] - productive_rule.delta,
                    }
        row = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "benchmark": config["benchmark"],
            "method": config["method"],
            "seed": config["seed"],
            "iteration": iteration,
            "component_cost": {
                "train": train_cost,
                "calibration": calibration_cost,
                "diagnostics": diagnostics_cost,
                "total": total_cost,
            },
            "productive_exit": {
                "evaluation_status":
                    "enabled" if productive_rule is not None else "not_configured",
                "event_observed": productive_iteration is not None,
                "first_detection_iteration": productive_iteration,
                "first_detection_status": productive_state,
                "post_escape": post_escape,
            },
            **metrics,
        }
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        np.savez(
            checkpoint_dir / f"checkpoint_iteration_{iteration:06d}.npz",
            iteration=np.asarray(iteration),
            parameters=parameters,
            train_loss=np.asarray(metrics["train_loss"]),
            test_loss=np.asarray(metrics["test_loss"]),
            recovery_error=np.asarray(metrics["recovery_error"]),
            generalization_gap=np.asarray(metrics["generalization_gap"]),
        )
        rng_state = {
            "batch_rng": optimizer._batch_rng.bit_generator.state,
            "noise_rng": optimizer._noise_rng.bit_generator.state,
        }
        (checkpoint_dir / f"rng_state_iteration_{iteration:06d}.json").write_text(
            json.dumps(rng_state, allow_nan=False),
            encoding="utf-8",
        )

    if 0 in measurement_iterations:
        record(0)
    termination_reason = "step_limit"
    attempted_iteration = 0
    for iteration in range(1, config["step_limit"] + 1):
        step_cost = optimizer.batch_size
        attempted_iteration = iteration
        total_before = train_cost + calibration_cost + diagnostics_cost
        if (
            budget.total is not None
            and total_before + step_cost > budget.total
        ):
            termination_reason = "component_budget"
            break
        if budget.train is not None and train_cost + step_cost > budget.train:
            termination_reason = "component_budget"
            break
        if (
            budget.calibration is not None
            and calibration_cost > budget.calibration
        ):
            termination_reason = "component_budget"
            break
        if (
            budget.diagnostics is not None
            and diagnostics_cost > budget.diagnostics
        ):
            termination_reason = "component_budget"
            break
        result = optimizer.step(parameters, benchmark)
        parameters = result.x
        train_cost += result.component_evals
        if not np.isfinite(parameters).all():
            termination_reason = "nonfinite_state"
            break
        if iteration in measurement_iterations:
            record(iteration)
    run_dir.joinpath("termination.json").write_text(json.dumps({
        "schema_version": 1,
        "experiment_id": experiment_id,
        "termination_reason": termination_reason,
        "attempted_iteration": attempted_iteration,
        "component_cost": {
            "train": train_cost,
            "calibration": calibration_cost,
            "diagnostics": diagnostics_cost,
            "total": train_cost + calibration_cost + diagnostics_cost,
        },
        "productive_exit": {
            "event_observed": productive_iteration is not None,
            "first_detection_iteration": productive_iteration,
            "post_escape": post_escape,
        },
        "last_valid_iteration": (
            attempted_iteration - 1
            if termination_reason in ("nonfinite_state", "component_budget")
            else attempted_iteration
        ),
    }, indent=2, allow_nan=False), encoding="utf-8")
    return run_dir


def run_benchmark_series(config_path, output_root):
    config_path = Path(config_path)
    output_root = Path(output_root)
    grid = expand_benchmark_grid(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    run_dirs = [run_benchmark(config, output_root) for config in grid]
    return run_dirs


def run_manifest(manifest_path, output_root, *, expected_count, series_name):
    manifest_path = Path(manifest_path)
    configs = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(configs, list) or len(configs) != expected_count:
        raise ValueError(
            f"{series_name} manifest must contain {expected_count} runs"
        )
    hashes = [canonical_config_hash(config) for config in configs]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f"{series_name} manifest contains duplicate configurations")

    benchmark_cache = {}
    calibrated_methods = {
        "SGD_RELATIVE_ISOTROPIC",
        "FULL_BATCH_TRACE_MATCHED",
        "ANISOTROPIC_TRACE_MATCHED",
        "SGD_ISOTROPIC_TRACE_MATCHED",
    }
    for config in configs:
        validate_run_config(config)
        benchmark_key = tuple(sorted(
            (key, json.dumps(value, sort_keys=True))
            for key, value in config.items()
            if key not in {
                "learning_rate", "batch_size", "seed", "method",
                "temperature", "relative_intensity", "control_type",
                "measurement_iterations", "component_budget", "productive_exit",
                "heldout_policy",
            }
        )) + (("seed", str(config["seed"])),)
        if benchmark_key not in benchmark_cache:
            benchmark_cache[benchmark_key] = build_benchmark(config)
        benchmark = benchmark_cache[benchmark_key]
        if config["batch_size"] > benchmark.population_size:
            raise ValueError(
                f"batch_size {config['batch_size']} exceeds population "
                f"{benchmark.population_size} for {config['study']}"
            )
        if (config["method"] in calibrated_methods
                or config.get("estimate_unstable_subspace", False)):
            diagnostic_budget = config.get("component_budget", {}).get("diagnostics")
            expected_diagnostics = benchmark.population_size
            if (config["method"] == "ANISOTROPIC_TRACE_MATCHED"
                    or config.get("estimate_unstable_subspace", False)):
                dimension = (
                    benchmark.dimension
                    if isinstance(benchmark, RobustPhaseRetrievalBenchmark)
                    else benchmark.parameter_dimension
                )
                hessian_sample_size = min(
                    config.get("unstable_hessian_sample_size", 32),
                    benchmark.population_size,
                )
                expected_diagnostics += (dimension + 1) * hessian_sample_size
            expected_diagnostics += config.get(
                "diagnostics_component_evals",
                0,
            )
            if (diagnostic_budget is not None
                    and expected_diagnostics > diagnostic_budget):
                raise ValueError(
                    f"diagnostics require {expected_diagnostics} component evaluations "
                    f"but budget is {diagnostic_budget} for {config['study']}"
                )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    existing_hashes = set()
    for existing in output_root.rglob("config.json"):
        try:
            metadata = json.loads(existing.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if metadata.get("config_hash"):
            if not (existing.parent / "termination.json").is_file():
                raise RuntimeError(f"Partial or interrupted run exists: {existing.parent}")
            existing_hashes.add(metadata["config_hash"])
    duplicates = existing_hashes.intersection(hashes)
    if duplicates:
        raise RuntimeError(
            f"{len(duplicates)} {series_name} configurations already exist"
        )

    run_dirs = []
    for index, config in enumerate(configs, start=1):
        validate_run_config(config)
        run_dirs.append(
            run_benchmark(config, output_root, known_hashes=existing_hashes)
        )
        if index % 25 == 0 or index == len(configs):
            print(f"completed {index}/{len(configs)} {series_name} runs", flush=True)
    return run_dirs


def run_main_manifest(manifest_path, output_root):
    return run_manifest(
        manifest_path,
        output_root,
        expected_count=2430,
        series_name="primary",
    )


def run_final_manifest(manifest_path, output_root):
    return run_manifest(
        manifest_path,
        output_root,
        expected_count=2340,
        series_name="family-specific final",
    )


def select_primary_noise_by_validation(root, *, output_path=None):
    """Select temperature/rho by mean validation loss, never by test metrics."""
    root = Path(root)
    candidates = defaultdict(list)
    selected_rows = {}
    for config_path in root.rglob("config.json"):
        try:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            termination = json.loads(
                (config_path.parent / "termination.json").read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            continue
        config = metadata.get("config", {})
        method = config.get("method")
        if method not in ("SGLD", "SGD_RELATIVE_ISOTROPIC"):
            continue
        metric_path = config_path.parent / "benchmark_metrics.jsonl"
        metric_rows = [
            json.loads(line)
            for line in metric_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        final_iteration = config.get("step_limit")
        final_row = next(
            (row for row in metric_rows if row["iteration"] == final_iteration),
            None,
        )
        if (termination.get("termination_reason") != "step_limit"
                or final_row is None):
            continue
        key = (
            config.get("study", config["benchmark"]),
            config["benchmark"],
            config["learning_rate"],
            config["batch_size"],
            method,
        )
        value = (
            config["temperature"]
            if method == "SGLD"
            else config["relative_intensity"]
        )
        candidates[(key, value)].append(final_row)
        selected_rows[(key, value, config["seed"])] = final_row

    grouped = defaultdict(list)
    for (key, value), rows in candidates.items():
        validation_losses = [row["validation_loss"] for row in rows]
        mean, half_width = ci95(validation_losses)
        grouped[key].append({
            "candidate": value,
            "repeat_count": len(rows),
            "validation_loss_mean": mean,
            "validation_loss_ci95_low": mean - half_width,
            "validation_loss_ci95_high": mean + half_width,
        })

    report = []
    for key, values in sorted(grouped.items()):
        best = min(values, key=lambda row: (
            row["validation_loss_mean"],
            row["candidate"],
        ))
        study, benchmark, learning_rate, batch_size, method = key
        chosen_results = [
            selected_rows[(key, best["candidate"], seed)]
            for seed in sorted({
                seed for (candidate_key, value, seed) in selected_rows
                if candidate_key == key and value == best["candidate"]
            })
        ]
        output = {
            "study": study,
            "benchmark": benchmark,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "method": method,
            "selected_parameter": (
                "temperature" if method == "SGLD" else "relative_intensity"
            ),
            "selected_value": best["candidate"],
            "selection_metric": "mean validation_loss at step_limit",
            "validation_repeat_count": best["repeat_count"],
            "selected_validation_loss_mean": best["validation_loss_mean"],
            "selected_validation_loss_ci95_low": best["validation_loss_ci95_low"],
            "selected_validation_loss_ci95_high": best["validation_loss_ci95_high"],
            "candidates": sorted(values, key=lambda row: row["candidate"]),
        }
        for metric in ("test_loss", "recovery_error", "generalization_gap"):
            mean, half_width = ci95([row[metric] for row in chosen_results])
            output[f"heldout_{metric}_mean"] = mean
            output[f"heldout_{metric}_ci95_low"] = mean - half_width
            output[f"heldout_{metric}_ci95_high"] = mean + half_width
        report.append(output)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def build_transfer_calibration(calibration_path, *, output_path=None):
    """Freeze each noise setting at the smallest batch size for transfer tests."""
    calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in calibration:
        groups[(
            row["study"],
            row["benchmark"],
            row["learning_rate"],
            row["method"],
        )].append(row)
    report = []
    for key, rows in sorted(groups.items()):
        source = min(rows, key=lambda row: row["batch_size"])
        report.append({
            "study": key[0],
            "benchmark": key[1],
            "learning_rate": key[2],
            "method": key[3],
            "calibration_batch_size": source["batch_size"],
            "applies_to_batch_sizes": sorted(
                row["batch_size"] for row in rows
            ),
            "selected_parameter": source["selected_parameter"],
            "selected_value": source["selected_value"],
            "selection_metric": "mean validation_loss at step_limit",
            "validation_repeat_count": source["validation_repeat_count"],
            "source_validation_loss_mean":
                source["selected_validation_loss_mean"],
            "source_validation_loss_ci95": [
                source["selected_validation_loss_ci95_low"],
                source["selected_validation_loss_ci95_high"],
            ],
        })
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def build_primary_comparison_report(
    root,
    calibration_path,
    *,
    output_path=None,
    baseline_method="SGD",
):
    """Compare validation-selected settings with a paired-seed baseline on test."""
    if baseline_method not in ("SGD", "SGLD", "SGD_RELATIVE_ISOTROPIC"):
        raise ValueError("unsupported comparison baseline")
    root = Path(root)
    calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    selected = {}
    for row in calibration:
        batch_sizes = row.get("applies_to_batch_sizes")
        if batch_sizes is None:
            batch_sizes = [row["batch_size"]]
        for batch_size in batch_sizes:
            selected[(
                row["study"],
                row["benchmark"],
                row["learning_rate"],
                batch_size,
                row["method"],
            )] = row["selected_value"]
    results = defaultdict(dict)
    costs = defaultdict(dict)
    for config_path in root.rglob("config.json"):
        try:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            termination = json.loads(
                (config_path.parent / "termination.json").read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            continue
        config = metadata.get("config", {})
        if termination.get("termination_reason") != "step_limit":
            continue
        final_iteration = config.get("step_limit")
        rows = [
            json.loads(line)
            for line in (config_path.parent / "benchmark_metrics.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        final_row = next(
            (row for row in rows if row["iteration"] == final_iteration),
            None,
        )
        if final_row is None:
            continue
        base_key = (
            config.get("study", config["benchmark"]),
            config["benchmark"],
            config["learning_rate"],
            config["batch_size"],
        )
        method = config["method"]
        if method == "SGD":
            key = (*base_key, method)
        elif method in ("SGLD", "SGD_RELATIVE_ISOTROPIC"):
            candidate = (
                config["temperature"]
                if method == "SGLD"
                else config["relative_intensity"]
            )
            if selected.get((*base_key, method)) != candidate:
                continue
            key = (*base_key, method)
        else:
            continue
        results[key][config["seed"]] = final_row
        costs[key][config["seed"]] = termination["component_cost"]["total"]

    report = []
    strata = sorted({key[:-1] for key in selected})
    for stratum in strata:
        baseline_key = (*stratum, baseline_method)
        baseline = results.get(baseline_key, {})
        for method in ("SGLD", "SGD_RELATIVE_ISOTROPIC"):
            if method == baseline_method:
                continue
            key = (*stratum, method)
            observed = results.get(key, {})
            common = sorted(set(baseline) & set(observed))
            if not common:
                continue
            item = {
                "study": stratum[0],
                "benchmark": stratum[1],
                "learning_rate": stratum[2],
                "batch_size": stratum[3],
                "method": method,
                "comparison_baseline": baseline_method,
                "selected_value": selected[key],
                "paired_seed_count": len(common),
                "test_reused_for_selection": False,
            }
            for metric in ("test_loss", "recovery_error", "generalization_gap"):
                left = {seed: baseline[seed][metric] for seed in common}
                right = {seed: observed[seed][metric] for seed in common}
                comparison_seed = int(hashlib.sha256(
                    repr((stratum, method, baseline_method, metric)).encode("utf-8")
                ).hexdigest()[:8], 16)
                item[f"{metric}_selected_minus_{baseline_method.lower()}"] = (
                    paired_bootstrap_difference(
                        left,
                        right,
                        replicates=5000,
                        seed=comparison_seed,
                    )
                )
            item["component_cost_mean"] = float(np.mean([
                costs[key][seed] for seed in common
            ]))
            report.append(item)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def resume_benchmark(run_dir, *, additional_steps):
    """Continue a run from its highest valid checkpoint in-place."""
    run_dir = Path(run_dir)
    if type(additional_steps) is not int or additional_steps < 1:
        raise ValueError("additional_steps must be a positive integer")
    metadata = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )
    config = metadata["config"]
    benchmark = build_benchmark(config)
    validate_run_config(config)
    checkpoints = sorted((run_dir / "checkpoints").glob(
        "checkpoint_iteration_*.npz"
    ))
    if not checkpoints:
        raise ValueError("run has no checkpoint to resume")
    checkpoint = checkpoints[-1]
    with np.load(checkpoint, allow_pickle=False) as saved:
        parameters = saved["parameters"].copy()
        start_iteration = int(saved["iteration"])
    initial_state = None
    if "unstable_basis" in config:
        initial_checkpoint = run_dir / "checkpoints" / (
            "checkpoint_iteration_000000.npz"
        )
        with np.load(initial_checkpoint, allow_pickle=False) as saved:
            initial_state = saved["parameters"].copy()

    rng_path = (run_dir / "checkpoints" / (
        "rng_state_iteration_" + f"{start_iteration:06d}" + ".json"
    ))
    if not rng_path.is_file():
        raise ValueError("checkpoint does not contain RNG state")
    rng_state = json.loads(rng_path.read_text(encoding="utf-8"))

    optimizer = build_optimizer(config, benchmark)
    optimizer._batch_rng.bit_generator.state = rng_state["batch_rng"]
    optimizer._noise_rng.bit_generator.state = rng_state["noise_rng"]
    if hasattr(optimizer, "_step_index"):
        optimizer._step_index = start_iteration

    journal = run_dir / "benchmark_metrics.jsonl"
    previous_termination = {}
    termination_path = run_dir / "termination.json"
    if termination_path.is_file():
        previous_termination = json.loads(
            termination_path.read_text(encoding="utf-8")
        )
    previous_cost = previous_termination.get("component_cost", {})
    train_cost = int(previous_cost.get("train", start_iteration * config["batch_size"]))
    calibration_cost = int(previous_cost.get("calibration", 0))
    diagnostics_cost = int(previous_cost.get("diagnostics", 0))
    termination = {"termination_reason": "step_limit"}
    target_iteration = start_iteration + additional_steps
    for iteration in range(start_iteration + 1, target_iteration + 1):
        result = optimizer.step(parameters, benchmark)
        parameters = result.x
        train_cost += result.component_evals
        if not np.isfinite(parameters).all():
            termination = {
                "termination_reason": "nonfinite_state",
                "attempted_iteration": iteration,
                "last_valid_iteration": iteration - 1,
            }
            break
        metrics = benchmark.evaluation(parameters)
        if "unstable_basis" in config:
            basis = np.asarray(config["unstable_basis"], dtype=float)
            if initial_state is None:
                raise ValueError(
                    "unstable-subspace checkpoint is missing iteration zero"
                )
            projection = basis.T @ (parameters - initial_state)
            metrics["unstable_subspace_displacement"] = float(
                np.linalg.norm(projection)
            )
            metrics["unstable_subspace_projection"] = projection.tolist()
        row = {
            "schema_version": 1,
            "experiment_id": metadata["experiment_id"],
            "benchmark": config["benchmark"],
            "method": config["method"],
            "seed": config["seed"],
            "iteration": iteration,
            "component_cost": {
                "train": train_cost,
                "calibration": calibration_cost,
                "diagnostics": diagnostics_cost,
                "total": train_cost + calibration_cost + diagnostics_cost,
            },
            **metrics,
        }
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        np.savez(
            run_dir / "checkpoints" / f"checkpoint_iteration_{iteration:06d}.npz",
            iteration=np.asarray(iteration),
            parameters=parameters,
            train_loss=np.asarray(metrics["train_loss"]),
            test_loss=np.asarray(metrics["test_loss"]),
            recovery_error=np.asarray(metrics["recovery_error"]),
            generalization_gap=np.asarray(metrics["generalization_gap"]),
        )
        rng_state = {
            "batch_rng": optimizer._batch_rng.bit_generator.state,
            "noise_rng": optimizer._noise_rng.bit_generator.state,
        }
        (run_dir / "checkpoints" / (
            f"rng_state_iteration_{iteration:06d}.json"
        )).write_text(
            json.dumps(rng_state, allow_nan=False),
            encoding="utf-8",
        )
    else:
        termination = {
            "termination_reason": "step_limit",
            "attempted_iteration": target_iteration,
            "last_valid_iteration": target_iteration,
        }
    termination["component_cost"] = {
        "train": train_cost,
        "calibration": calibration_cost,
        "diagnostics": diagnostics_cost,
        "total": train_cost + calibration_cost + diagnostics_cost,
    }
    termination["schema_version"] = 1
    termination["experiment_id"] = metadata["experiment_id"]
    (run_dir / "termination.json").write_text(
        json.dumps(termination, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return run_dir


def ci95(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None, None
    mean = float(values.mean())
    if values.size == 1:
        return mean, mean
    standard_error = float(values.std(ddof=1) / math.sqrt(values.size))
    sample_count = int(values.size)
    t_critical = {
        2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776,
        6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
        10: 2.262, 11: 2.201, 12: 2.179, 15: 2.145,
        20: 2.093, 30: 2.042,
    }
    critical = t_critical.get(sample_count)
    if critical is None:
        critical = 1.96
    return mean, critical * standard_error


def build_statistical_report(root):
    root = Path(root)
    groups = defaultdict(list)
    for path in root.rglob("benchmark_metrics.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["benchmark"], row["method"], row["iteration"])
            groups[key].append(row)

    report = []
    for (benchmark, method, iteration), rows in sorted(
        groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
    ):
        item = {
            "benchmark": benchmark,
            "method": method,
            "iteration": iteration,
            "repeat_count": len({row["seed"] for row in rows}),
        }
        for metric in METRICS:
            mean, half_width = ci95([row[metric] for row in rows])
            item[f"{metric}_mean"] = mean
            item[f"{metric}_ci95_low"] = None if mean is None else mean - half_width
            item[f"{metric}_ci95_high"] = None if mean is None else mean + half_width
        report.append(item)
    return report


def build_condition_statistical_report(root):
    """Report each final-grid condition separately, rather than pooling settings."""
    root = Path(root)
    parameter_names = (
        "learning_rate",
        "batch_size",
        "temperature",
        "relative_intensity",
        "early_fraction",
        "early_multiplier",
        "isotropic_target_trace",
        "isotropic_control",
    )
    groups = defaultdict(list)
    for config_path in root.rglob("config.json"):
        try:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            config = metadata["config"]
            metric_path = config_path.parent / "benchmark_metrics.jsonl"
            rows = [
                json.loads(line)
                for line in metric_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, KeyError, json.JSONDecodeError):
            continue
        parameters = tuple(
            (name, config[name])
            for name in parameter_names
            if name in config
        )
        for row in rows:
            key = (
                config.get("study", config["benchmark"]),
                config["benchmark"],
                config["method"],
                parameters,
                row["iteration"],
            )
            groups[key].append(row)

    report = []
    for (study, benchmark, method, parameters, iteration), rows in sorted(
        groups.items(),
        key=lambda item: (
            item[0][0], item[0][2], item[0][3], item[0][4]
        ),
    ):
        item = {
            "study": study,
            "benchmark": benchmark,
            "method": method,
            "parameters": dict(parameters),
            "iteration": iteration,
            "repeat_count": len({row["seed"] for row in rows}),
        }
        for metric in (
            "train_loss",
            "validation_loss",
            "test_loss",
            "recovery_error",
            "generalization_gap",
        ):
            mean, half_width = ci95([row[metric] for row in rows])
            item[f"{metric}_mean"] = mean
            item[f"{metric}_ci95_low"] = mean - half_width
            item[f"{metric}_ci95_high"] = mean + half_width
        item["component_cost_mean"] = float(np.mean([
            row["component_cost"]["total"] for row in rows
        ]))
        report.append(item)
    return report


def build_schedule_paired_report(root, *, output_path=None):
    """Pair early schedules with fixed-temperature SGLD at the same condition."""
    root = Path(root)
    fixed = defaultdict(dict)
    scheduled = defaultdict(dict)
    for config_path in root.rglob("config.json"):
        try:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            config = metadata["config"]
            termination = json.loads(
                (config_path.parent / "termination.json").read_text(encoding="utf-8")
            )
            rows = [
                json.loads(line)
                for line in (config_path.parent / "benchmark_metrics.jsonl")
                .read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, KeyError, json.JSONDecodeError):
            continue
        if termination.get("termination_reason") != "step_limit":
            continue
        final_row = next(
            (
                row for row in rows
                if row["iteration"] == config.get("step_limit")
            ),
            None,
        )
        if final_row is None:
            continue
        base = (
            config.get("study", config["benchmark"]),
            config["benchmark"],
            config["learning_rate"],
            config["batch_size"],
            config["temperature"],
        )
        if config["method"] == "SGLD":
            fixed[base][config["seed"]] = final_row
        elif config["method"] == "SGLD_EARLY_SCHEDULE":
            schedule_key = (
                *base,
                config["early_fraction"],
                config["early_multiplier"],
            )
            scheduled[schedule_key][config["seed"]] = final_row

    report = []
    for key, scheduled_rows in sorted(scheduled.items()):
        base, early_fraction, early_multiplier = key[:5], key[5], key[6]
        fixed_rows = fixed.get(base, {})
        common = sorted(set(fixed_rows) & set(scheduled_rows))
        if not common:
            continue
        study, benchmark, learning_rate, batch_size, temperature = base
        item = {
            "study": study,
            "benchmark": benchmark,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "temperature": temperature,
            "early_fraction": early_fraction,
            "early_multiplier": early_multiplier,
            "paired_seed_count": len(common),
            "test_reused_for_selection": False,
        }
        for metric in (
            "validation_loss",
            "test_loss",
            "recovery_error",
            "generalization_gap",
        ):
            left = {seed: fixed_rows[seed][metric] for seed in common}
            right = {seed: scheduled_rows[seed][metric] for seed in common}
            comparison_seed = int(hashlib.sha256(
                repr((key, metric)).encode("utf-8")
            ).hexdigest()[:8], 16)
            item[f"{metric}_schedule_minus_fixed"] = paired_bootstrap_difference(
                left,
                right,
                replicates=5000,
                seed=comparison_seed,
            )
        report.append(item)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def write_statistical_report(report, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "benchmark_statistical_report.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    csv_path = root / "benchmark_statistical_report.csv"
    if report:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
    else:
        csv_path.write_text("", encoding="utf-8")
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", required=True, type=Path)
    run_parser.add_argument("--output", type=Path, default=Path("results/runs"))
    main_parser = subparsers.add_parser("run-main")
    main_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("results/main_paired_series/main_paired_series.json"),
    )
    main_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/main_series_runs"),
    )
    final_parser = subparsers.add_parser("run-final")
    final_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("results/final_grid/final_experiment_grid.json"),
    )
    final_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/final_series_runs"),
    )
    manifest_parser = subparsers.add_parser("run-manifest")
    manifest_parser.add_argument("--manifest", required=True, type=Path)
    manifest_parser.add_argument("--output", required=True, type=Path)
    manifest_parser.add_argument("--expected-count", required=True, type=int)
    manifest_parser.add_argument("--series-name", default="custom")
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("root", nargs="?", type=Path, default=Path("results/runs"))
    report_parser.add_argument("--output", type=Path, default=Path("results/reports"))
    paired_parser = subparsers.add_parser("paired")
    paired_parser.add_argument("root", nargs="?", type=Path, default=Path("results/runs"))
    paired_parser.add_argument("--output", type=Path, default=Path("results/reports"))
    paired_parser.add_argument("--metric", default="test_loss")
    paired_parser.add_argument("--left", default="SGD")
    paired_parser.add_argument("--right", default="SGLD")
    paired_parser.add_argument("--iteration", type=int)
    escape_parser = subparsers.add_parser("escape-summary")
    escape_parser.add_argument("root", nargs="?", type=Path, default=Path("results/runs"))
    escape_parser.add_argument("--output", type=Path, default=Path("results/reports"))
    resume_parser = subparsers.add_parser("resume")
    resume_parser.add_argument("run_dir", type=Path)
    resume_parser.add_argument("--additional-steps", type=int, required=True)
    censor_parser = subparsers.add_parser("censor-summary")
    censor_parser.add_argument("root", nargs="?", type=Path, default=Path("results/runs"))
    censor_parser.add_argument("--output", type=Path, default=Path("results/reports"))
    calibration_parser = subparsers.add_parser("calibrate")
    calibration_parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("results/main_series_runs"),
    )
    calibration_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/reports/primary_noise_calibration.json"),
    )
    comparison_parser = subparsers.add_parser("compare-primary")
    comparison_parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("results/main_series_runs"),
    )
    comparison_parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("results/main_series_runs/primary_noise_calibration.json"),
    )
    comparison_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/main_series_runs/primary_noise_test_comparison.json"),
    )
    comparison_parser.add_argument("--baseline", default="SGD")
    condition_report_parser = subparsers.add_parser("condition-report")
    condition_report_parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("results/final_series_runs"),
    )
    condition_report_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/final_series_runs/final_grid_condition_report.json"),
    )
    schedule_report_parser = subparsers.add_parser("h3-report")
    schedule_report_parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("results/final_series_runs"),
    )
    schedule_report_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/final_series_runs/h3_schedule_paired_report.json"),
    )
    transfer_parser = subparsers.add_parser("transfer-calibrate")
    transfer_parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("results/main_series_runs/primary_noise_calibration.json"),
    )
    transfer_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/main_series_runs/primary_noise_transfer_calibration.json"),
    )
    args = parser.parse_args()

    if args.command == "run":
        run_dirs = run_benchmark_series(args.config, args.output)
        print(json.dumps([str(path) for path in run_dirs], indent=2))
    elif args.command == "run-main":
        run_dirs = run_main_manifest(args.manifest, args.output)
        print(json.dumps({"completed_runs": len(run_dirs)}, indent=2))
    elif args.command == "run-final":
        run_dirs = run_final_manifest(args.manifest, args.output)
        print(json.dumps({"completed_runs": len(run_dirs)}, indent=2))
    elif args.command == "run-manifest":
        run_dirs = run_manifest(
            args.manifest,
            args.output,
            expected_count=args.expected_count,
            series_name=args.series_name,
        )
        print(json.dumps({"completed_runs": len(run_dirs)}, indent=2))
    elif args.command == "report":
        report = build_statistical_report(args.root)
        paths = write_statistical_report(report, args.output)
        print(json.dumps([str(path) for path in paths], indent=2))
    elif args.command == "paired":
        result = build_paired_report(
            args.root,
            metric=args.metric,
            method_left=args.left,
            method_right=args.right,
            iteration=args.iteration,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "paired_difference.json"
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"paired_difference": str(path), **result}, indent=2))
    elif args.command == "escape-summary":
        rows = build_escape_summary(args.root)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "escape_summary.json"
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"escape_summary": str(path), "runs": len(rows)}, indent=2))
    elif args.command == "resume":
        resumed = resume_benchmark(
            args.run_dir,
            additional_steps=args.additional_steps,
        )
        print(json.dumps({"resumed_run": str(resumed)}, indent=2))
    elif args.command == "censor-summary":
        rows = censor_summary(args.root)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "censor_summary.json"
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"censor_summary": str(path), "groups": len(rows)}, indent=2))
    elif args.command == "calibrate":
        report = select_primary_noise_by_validation(
            args.root,
            output_path=args.output,
        )
        print(json.dumps({
            "calibration_report": str(args.output),
            "selected_strata": len(report),
        }, indent=2))
    elif args.command == "compare-primary":
        report = build_primary_comparison_report(
            args.root,
            args.calibration,
            output_path=args.output,
            baseline_method=args.baseline,
        )
        print(json.dumps({
            "comparison_report": str(args.output),
            "paired_comparisons": len(report),
        }, indent=2))
    elif args.command == "condition-report":
        report = build_condition_statistical_report(args.root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "condition_report": str(args.output),
            "conditions": len(report),
        }, indent=2))
    elif args.command == "h3-report":
        report = build_schedule_paired_report(
            args.root,
            output_path=args.output,
        )
        print(json.dumps({
            "h3_schedule_report": str(args.output),
            "paired_conditions": len(report),
        }, indent=2))
    elif args.command == "transfer-calibrate":
        report = build_transfer_calibration(
            args.calibration,
            output_path=args.output,
        )
        print(json.dumps({
            "transfer_calibration": str(args.output),
            "source_calibrations": len(report),
        }, indent=2))


if __name__ == "__main__":
    main()
