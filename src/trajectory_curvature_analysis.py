"""Train-only Hessian diagnostics along saved ReLU trajectories."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .benchmark_series import (
    _training_component_gradient,
    build_benchmark,
)
from .statistical_inference import (
    holm_adjust,
    paired_bootstrap_difference,
    paired_permutation_pvalue,
)


METHODS = (
    "SGD",
    "SGD_ISOTROPIC_TRACE_MATCHED",
    "ANISOTROPIC_TRACE_MATCHED",
)


def finite_difference_train_hessian(
    parameters,
    component_gradient,
    sample_indices,
    *,
    epsilon=1e-4,
):
    """Estimate a symmetrized train Hessian from fixed component gradients."""
    parameters = np.asarray(parameters, dtype=float)
    sample_indices = tuple(int(index) for index in sample_indices)
    if parameters.ndim != 1 or not np.isfinite(parameters).all():
        raise ValueError("parameters must be a finite vector")
    if not sample_indices:
        raise ValueError("sample_indices must not be empty")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")

    def mean_gradient(point):
        gradients = np.vstack([
            component_gradient(point, index)
            for index in sample_indices
        ])
        if gradients.shape != (len(sample_indices), parameters.size):
            raise ValueError("component gradients have incompatible dimensions")
        return gradients.mean(axis=0)

    base_gradient = mean_gradient(parameters)
    hessian = np.empty((parameters.size, parameters.size), dtype=float)
    for column in range(parameters.size):
        step = epsilon * max(1.0, abs(float(parameters[column])))
        perturbed = parameters.copy()
        perturbed[column] += step
        hessian[:, column] = (
            mean_gradient(perturbed) - base_gradient
        ) / step
    return 0.5 * (hessian + hessian.T)


def _read_contexts(index_path):
    contexts = defaultdict(list)
    for item in json.loads(Path(index_path).read_text(encoding="utf-8")):
        contexts[item["config_hash"]].extend(item["contexts"])
    return contexts


def _load_selected_runs(run_root, contexts_by_hash):
    runs = []
    for config_path in Path(run_root).rglob("config.json"):
        metadata = json.loads(config_path.read_text(encoding="utf-8"))
        config_hash = metadata.get("config_hash")
        contexts = contexts_by_hash.get(config_hash, ())
        config = metadata["config"]
        is_relu_hypothesis = (
            config.get("benchmark") == "small_relu"
            and any(item.get("hypothesis") == "H2_H4" for item in contexts)
        )
        is_phase_retrieval_hypothesis = (
            config.get("benchmark") == "robust_phase_retrieval"
            and any(
                item.get("hypothesis") in ("H1", "H3", "H5")
                for item in contexts
            )
        )
        if not (is_relu_hypothesis or is_phase_retrieval_hypothesis):
            continue
        if not (config_path.parent / "termination.json").is_file():
            raise FileNotFoundError(
                f"run has no termination record: {config_path.parent}"
            )
        runs.append((config_path.parent, metadata))
    return runs


def _is_selected_phase_retrieval_config(config, selection):
    study = "robust_phase_retrieval"
    if config.get("study") != study or config.get("dimension") != 16:
        return False
    if config.get("seed") not in selection["new_seeds"]:
        return False
    if config.get("learning_rate") != selection["selected_learning_rates"][study]:
        return False
    batch_size = config.get("batch_size")
    source_batch_size = selection["source_batch_sizes"][study]
    target_batch_size = 2 if source_batch_size == 1 else 16
    method = config.get("method")
    if batch_size == source_batch_size:
        if method == "SGD":
            return True
        if method == "SGD_RELATIVE_ISOTROPIC":
            return config.get("relative_intensity") == (
                selection["validation_selected_relative_intensities"][study]
            )
        if method in ("SGLD", "SGLD_EARLY_SCHEDULE"):
            return config.get("temperature") == (
                selection["selected_temperatures"][study]
            )
    if batch_size == target_batch_size:
        if method == "SGD_RELATIVE_ISOTROPIC":
            return config.get("relative_intensity") == (
                selection["validation_selected_relative_intensities"][study]
            )
        if method == "SGLD":
            return config.get("temperature") == (
                selection["selected_temperatures"][study]
            )
    return False


def _summarize_values(values):
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("cannot summarize an empty group")
    sd = float(array.std(ddof=1)) if array.size > 1 else 0.0
    sem = sd / np.sqrt(array.size)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "sd": sd,
        "normal_approx_ci95": [
            float(array.mean() - 1.96 * sem),
            float(array.mean() + 1.96 * sem),
        ],
    }


def _analysis_study(config):
    if config["benchmark"] == "small_relu":
        return "small_relu"
    return config["study"]


def analyze_trajectory_curvature(
    run_root="results/focused_followup/runs",
    index_path="results/focused_followup/focused_hypothesis_index.json",
    selection_path="results/focused_followup/focused_hypothesis_selection.json",
    output_root="results/trajectory_curvature",
):
    selection = json.loads(
        Path(selection_path).read_text(encoding="utf-8")
    )
    contexts_by_hash = _read_contexts(index_path)
    candidate_runs = _load_selected_runs(run_root, contexts_by_hash)
    runs = [
        (run_dir, metadata)
        for run_dir, metadata in candidate_runs
        if (
            metadata["config"].get("benchmark") == "small_relu"
            or _is_selected_phase_retrieval_config(
                metadata["config"], selection
            )
        )
    ]
    if not runs:
        raise ValueError("no selected focused curvature runs found")

    rows = []
    total_component_gradient_evaluations = 0
    for run_dir, metadata in runs:
        config = metadata["config"]
        benchmark = build_benchmark(config)
        sample_count = min(
            config.get("unstable_hessian_sample_size", 32),
            benchmark.population_size,
        )
        sample_indices = np.sort(np.random.default_rng(
            config["seed"] + 104729
        ).choice(benchmark.population_size, size=sample_count, replace=False))
        initial_direction = None
        reference_direction_type = "iteration_zero_minimum_eigenvector"
        if "unstable_basis" in config:
            initial_direction = np.asarray(
                config["unstable_basis"], dtype=float
            )[:, 0]
            reference_direction_type = "initial_negative_eigenvector"
        for iteration in config["measurement_iterations"]:
            checkpoint_path = run_dir / "checkpoints" / (
                f"checkpoint_iteration_{iteration:06d}.npz"
            )
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"trajectory checkpoint is missing: {checkpoint_path}"
                )
            with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
                parameters = checkpoint["parameters"].copy()
            hessian = finite_difference_train_hessian(
                parameters,
                lambda point, index: _training_component_gradient(
                    benchmark, point, index
                ),
                sample_indices,
                epsilon=config.get("unstable_hessian_epsilon", 1e-4),
            )
            eigenvalues, eigenvectors = np.linalg.eigh(hessian)
            tolerance = config.get("unstable_curvature_tolerance", 1e-6)
            current_direction = eigenvectors[:, 0]
            if initial_direction is None and iteration == 0:
                initial_direction = current_direction.copy()
            if initial_direction is None:
                raise ValueError(
                    "curvature checkpoints must include iteration zero"
                )
            row = {
                "config_hash": metadata["config_hash"],
                "study": _analysis_study(config),
                "benchmark": config["benchmark"],
                "hidden_width": config.get("hidden_dim"),
                "dimension": config.get("dimension"),
                "parameter_dimension": parameters.size,
                "batch_size": config["batch_size"],
                "method": config["method"],
                "seed": config["seed"],
                "iteration": iteration,
                "train_sample_count": sample_count,
                "hessian_epsilon": config.get(
                    "unstable_hessian_epsilon", 1e-4
                ),
                "curvature_tolerance": tolerance,
                "minimum_eigenvalue": float(eigenvalues[0]),
                "second_minimum_eigenvalue": (
                    float(eigenvalues[1]) if eigenvalues.size > 1 else None
                ),
                "negative_eigenvalue_count": int(
                    np.count_nonzero(eigenvalues < -tolerance)
                ),
                "initial_direction_alignment": float(
                    abs(np.dot(initial_direction, current_direction))
                ),
                "reference_direction_type": reference_direction_type,
                "component_gradient_evaluations": (
                    parameters.size + 1
                ) * sample_count,
            }
            total_component_gradient_evaluations += (
                row["component_gradient_evaluations"]
            )
            rows.append(row)

    grouped = defaultdict(dict)
    for row in rows:
        key = (
            row["study"],
            row["hidden_width"],
            row["dimension"],
            row["batch_size"],
            row["seed"],
            row["iteration"],
        )
        if row["method"] in grouped[key]:
            raise ValueError(f"duplicate method result for {key}")
        grouped[key][row["method"]] = row

    aggregate = defaultdict(list)
    for row in rows:
        key = (
            row["study"],
            row["hidden_width"],
            row["dimension"],
            row["batch_size"],
            row["method"],
            row["iteration"],
        )
        aggregate[key].append(row)
    summaries = []
    for key, group in sorted(aggregate.items()):
        study, width, dimension, batch, method, iteration = key
        summaries.append({
            "study": study,
            "hidden_width": width,
            "dimension": dimension,
            "parameter_dimension": group[0]["parameter_dimension"],
            "batch_size": batch,
            "method": method,
            "iteration": iteration,
            "minimum_eigenvalue": _summarize_values([
                item["minimum_eigenvalue"] for item in group
            ]),
            "negative_eigenvalue_count": _summarize_values([
                item["negative_eigenvalue_count"] for item in group
            ]),
            "negative_curvature_prevalence": float(np.mean([
                item["negative_eigenvalue_count"] > 0 for item in group
            ])),
            "initial_direction_alignment": _summarize_values([
                item["initial_direction_alignment"] for item in group
            ]),
        })

    contrasts = []
    for width in (4, 8, 16):
        for batch in (4, 16):
            for iteration in (0, 25, 50, 100, 200, 500):
                matched = {
                    seed: grouped[("small_relu", width, None, batch, seed, iteration)]
                    for seed in sorted({
                        key[4] for key in grouped
                        if key[0] == "small_relu"
                        and key[1] == width
                        and key[3] == batch
                        and key[5] == iteration
                    })
                }
                for metric in (
                    "minimum_eigenvalue",
                    "negative_eigenvalue_count",
                ):
                    left = {
                        seed: arms["SGD_ISOTROPIC_TRACE_MATCHED"][metric]
                        for seed, arms in matched.items()
                    }
                    right = {
                        seed: arms["ANISOTROPIC_TRACE_MATCHED"][metric]
                        for seed, arms in matched.items()
                    }
                    contrast = paired_bootstrap_difference(
                        left,
                        right,
                        replicates=5000,
                        seed=12000 + len(contrasts),
                    )
                    differences = np.asarray([
                        right[seed] - left[seed]
                        for seed in sorted(left)
                    ], dtype=float)
                    contrasts.append({
                        "study": "small_relu",
                        "hidden_width": width,
                        "parameter_dimension": 7 * width + 1,
                        "batch_size": batch,
                        "iteration": iteration,
                        "outcome": metric,
                        "comparison": "ANISOTROPIC_TRACE_MATCHED - SGD_ISOTROPIC_TRACE_MATCHED",
                        **contrast,
                        "p_unadjusted": paired_permutation_pvalue(differences),
                    })

    for outcome in ("minimum_eigenvalue", "negative_eigenvalue_count"):
        family = [
            row for row in contrasts if row["outcome"] == outcome
        ]
        adjusted = holm_adjust([
            row["p_unadjusted"] for row in family
        ])
        for row, value in zip(family, adjusted):
            row["p_holm"] = value
            row["significant_holm_0_05"] = value < 0.05

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    raw_path = output_root / "trajectory_curvature_observations.json"
    raw_path.write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report = {
        "analysis": (
            "finite-difference symmetrized train-loss Hessian at saved ReLU "
            "and phase-retrieval checkpoints"
        ),
        "run_count": len(runs),
        "checkpoint_observation_count": len(rows),
        "seed_count": len({
            row["seed"] for row in rows
        }),
        "iterations": [0, 25, 50, 100, 200, 500],
        "benchmark_run_counts": {
            benchmark: sum(
                metadata["config"]["benchmark"] == benchmark
                for _, metadata in runs
            )
            for benchmark in (
                "small_relu",
                "robust_phase_retrieval",
            )
        },
        "train_only": True,
        "test_used_for_analysis": False,
        "train_sample_count": 32,
        "epsilon": 1e-4,
        "negative_curvature_tolerance": 1e-6,
        "component_gradient_evaluations": total_component_gradient_evaluations,
        "aggregate_summaries": summaries,
        "paired_anisotropic_vs_isotropic": contrasts,
        "interpretation_note": (
            "Hessian estimates use the same deterministic train-only component "
            "sample at each checkpoint. For ReLU, alignment is measured against "
            "the initialization negative-curvature direction; for phase retrieval, "
            "it is measured against the minimum-curvature eigenvector at iteration "
            "zero. Confidence intervals are normal-approximation intervals for "
            "descriptive summaries; ReLU anisotropic-vs-isotropic contrasts use "
            "bootstrap intervals, exact sign-flip tests, and Holm correction."
        ),
        "observations_file": raw_path.name,
    }
    report_path = output_root / "trajectory_curvature_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    csv_path = output_root / "trajectory_curvature_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "hidden_width",
                "parameter_dimension",
                "batch_size",
                "method",
                "iteration",
                "seed_count",
                "mean_minimum_eigenvalue",
                "negative_curvature_prevalence",
                "mean_negative_eigenvalue_count",
                "mean_initial_direction_alignment",
            ],
        )
        writer.writeheader()
        for row in summaries:
            writer.writerow({
                "hidden_width": row["hidden_width"],
                "parameter_dimension": row["parameter_dimension"],
                "batch_size": row["batch_size"],
                "method": row["method"],
                "iteration": row["iteration"],
                "seed_count": row["minimum_eigenvalue"]["n"],
                "mean_minimum_eigenvalue":
                    row["minimum_eigenvalue"]["mean"],
                "negative_curvature_prevalence":
                    row["negative_curvature_prevalence"],
                "mean_negative_eigenvalue_count":
                    row["negative_eigenvalue_count"]["mean"],
                "mean_initial_direction_alignment":
                    row["initial_direction_alignment"]["mean"],
            })
    return report_path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("results/focused_followup/runs"),
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("results/focused_followup/focused_hypothesis_index.json"),
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("results/focused_followup/focused_hypothesis_selection.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/trajectory_curvature"),
    )
    args = parser.parse_args()
    report_path, report = analyze_trajectory_curvature(
        args.run_root,
        args.index,
        args.selection,
        args.output,
    )
    print(json.dumps({
        "report": str(report_path),
        "runs": report["run_count"],
        "checkpoints": report["checkpoint_observation_count"],
        "component_gradient_evaluations":
            report["component_gradient_evaluations"],
    }, indent=2))


if __name__ == "__main__":
    main()
