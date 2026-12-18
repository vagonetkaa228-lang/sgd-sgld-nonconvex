"""Generate selected-setting trajectory and metric figures from saved runs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .statistical_inference import bootstrap_mean_ci


VISUALIZATION_SEEDS = (
    11, 23, 37, 53, 71, 89,
    191, 193, 197, 199, 211, 223,
)
METRICS = (
    "train_loss",
    "validation_loss",
    "test_loss",
    "recovery_error",
    "generalization_gap",
)
METHODS = (
    "SGD",
    "SGD_RELATIVE_ISOTROPIC",
    "SGLD",
    "SGLD_EARLY_SCHEDULE",
    "SGD_ISOTROPIC_TRACE_MATCHED",
    "FULL_BATCH_TRACE_MATCHED",
)
TITLES = {
    "smooth_2d_saddle": "Smooth 2D saddle",
    "nonsmooth_2d_saddle_c0": "Nonsmooth 2D saddle (c=0)",
    "nonsmooth_2d_saddle_c25": "Nonsmooth 2D saddle (c=0.25)",
    "robust_phase_retrieval": "Robust phase retrieval",
    "small_relu": "Small ReLU",
}


def _read_run(config_path):
    directory = config_path.parent
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    metrics_path = directory / "benchmark_metrics.jsonl"
    termination_path = directory / "termination.json"
    if not metrics_path.is_file() or not termination_path.is_file():
        return None
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "directory": directory,
        "config": metadata["config"],
        "rows": rows,
    }


def _matches_selected_config(config, study, selection):
    if config.get("study") != study:
        return False
    if config.get("seed") not in VISUALIZATION_SEEDS:
        return False
    if config.get("learning_rate") != selection["selected_learning_rates"][study]:
        return False
    if config.get("batch_size") != selection["source_batch_sizes"][study]:
        return False
    if study == "small_relu" and config.get("hidden_dim") != 8:
        return False
    if study == "robust_phase_retrieval" and config.get("dimension") != 16:
        return False

    method = config["method"]
    if method == "SGD_RELATIVE_ISOTROPIC":
        return (
            config.get("relative_intensity")
            == selection["validation_selected_relative_intensities"][study]
        )
    if method in ("SGLD", "SGLD_EARLY_SCHEDULE"):
        if config.get("temperature") != selection["selected_temperatures"][study]:
            return False
        if method == "SGLD_EARLY_SCHEDULE":
            return (
                config.get("early_fraction") == 0.25
                and config.get("early_multiplier") == 2.0
            )
    return method in METHODS


def _selected_runs(root, selection):
    grouped = defaultdict(dict)
    for config_path in Path(root).rglob("config.json"):
        run = _read_run(config_path)
        if run is None:
            continue
        config = run["config"]
        study = config.get("study")
        if study not in TITLES or not _matches_selected_config(
            config, study, selection
        ):
            continue
        method = config["method"]
        seed = config["seed"]
        key = (study, method)
        if seed in grouped[key]:
            raise ValueError(f"duplicate selected run for {study}/{method}/{seed}")
        grouped[key][seed] = run
    return grouped


def _mean_ci(values, *, seed):
    values = np.asarray(values, dtype=float)
    mean, low, high = bootstrap_mean_ci(
        values,
        replicates=3000,
        seed=seed,
    )
    return float(mean), float(low), float(high)


def _plot_metric_trajectories(grouped, output_root):
    import matplotlib.pyplot as plt

    output_root.mkdir(parents=True, exist_ok=True)
    output_files = []
    plot_summaries = []
    for study in TITLES:
        available = [
            method for method in METHODS
            if (study, method) in grouped
        ]
        if not available:
            raise ValueError(f"no selected method runs found for {study}")
        figure, axes = plt.subplots(2, 3, figsize=(15, 9), squeeze=False)
        flat_axes = axes.ravel()
        for metric_index, metric in enumerate(METRICS):
            axis = flat_axes[metric_index]
            for method_index, method in enumerate(available):
                by_seed = grouped[(study, method)]
                all_iterations = sorted(set.intersection(*[
                    {row["iteration"] for row in run["rows"]}
                    for run in by_seed.values()
                ]))
                means, lows, highs = [], [], []
                for iteration in all_iterations:
                    values = [
                        next(
                            row[metric] for row in run["rows"]
                            if row["iteration"] == iteration
                        )
                        for run in by_seed.values()
                    ]
                    mean, low, high = _mean_ci(
                        values,
                        seed=100000 + metric_index * 1000 + method_index * 100
                        + iteration,
                    )
                    means.append(mean)
                    lows.append(low)
                    highs.append(high)
                color = f"C{method_index}"
                axis.plot(
                    all_iterations,
                    means,
                    marker="o",
                    markersize=3,
                    linewidth=1.5,
                    color=color,
                    label=method,
                )
                axis.fill_between(
                    all_iterations,
                    lows,
                    highs,
                    color=color,
                    alpha=0.12,
                )
                plot_summaries.append({
                    "study": study,
                    "method": method,
                    "metric": metric,
                    "seed_count": len(by_seed),
                    "iterations": all_iterations,
                    "mean": means,
                    "ci95_low": lows,
                    "ci95_high": highs,
                })
            axis.set_title(metric.replace("_", " ").title())
            axis.set_xlabel("Iteration")
            axis.grid(alpha=0.25)
        flat_axes[-1].set_visible(False)
        axes[0, 0].set_ylabel(TITLES[study])
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            ncol=3,
            fontsize="small",
        )
        figure.suptitle(
            f"{TITLES[study]}: validation-selected settings, mean and 95% bootstrap CI"
        )
        figure.tight_layout(rect=(0, 0.08, 1, 0.95))
        path = output_root / f"metrics_{study}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        output_files.append(path)
    return output_files, plot_summaries


def _plot_2d_trajectories(grouped, output_root):
    import matplotlib.pyplot as plt

    output_files = []
    for study in (
        "smooth_2d_saddle",
        "nonsmooth_2d_saddle_c0",
        "nonsmooth_2d_saddle_c25",
    ):
        figure, (path_axis, loss_axis) = plt.subplots(
            1, 2, figsize=(12, 4.7)
        )
        methods = [
            method for method in METHODS
            if (study, method) in grouped
        ]
        c = 0.25 if study.endswith("c25") else 0.0
        for method_index, method in enumerate(methods):
            runs = grouped[(study, method)]
            method_states = []
            objective_by_iteration = defaultdict(list)
            for seed, run in sorted(runs.items()):
                states = []
                for iteration in (0, 25, 50, 100, 200, 500):
                    checkpoint_path = run["directory"] / "checkpoints" / (
                        f"checkpoint_iteration_{iteration:06d}.npz"
                    )
                    if not checkpoint_path.is_file():
                        raise FileNotFoundError(
                            f"missing 2-D parameter checkpoint: {checkpoint_path}"
                        )
                    with np.load(checkpoint_path, allow_pickle=False) as saved:
                        parameters = saved["parameters"].copy()
                    states.append(parameters[:2])
                    row = next(
                        item for item in run["rows"]
                        if item["iteration"] == iteration
                    )
                    objective_by_iteration[iteration].append(row["train_loss"])
                states = np.asarray(states, dtype=float)
                method_states.append(states)
                path_axis.plot(
                    states[:, 0],
                    states[:, 1],
                    color=f"C{method_index}",
                    alpha=0.18,
                    linewidth=0.8,
                )
            stacked = np.stack(method_states)
            mean_path = stacked.mean(axis=0)
            path_axis.plot(
                mean_path[:, 0],
                mean_path[:, 1],
                color=f"C{method_index}",
                marker="o",
                linewidth=2.2,
                label=method,
            )
            iterations = sorted(objective_by_iteration)
            means, lows, highs = [], [], []
            for index, iteration in enumerate(iterations):
                values = objective_by_iteration[iteration]
                mean, low, high = _mean_ci(
                    values,
                    seed=200000 + method_index * 100 + iteration,
                )
                means.append(mean)
                lows.append(low)
                highs.append(high)
            loss_axis.plot(
                iterations,
                means,
                marker="o",
                color=f"C{method_index}",
                label=method,
            )
            loss_axis.fill_between(
                iterations,
                lows,
                highs,
                color=f"C{method_index}",
                alpha=0.12,
            )
        path_axis.axvline(0.25, color="grey", linestyle="--", linewidth=1)
        path_axis.axvline(-0.25, color="grey", linestyle="--", linewidth=1)
        if c:
            u_values = np.linspace(-0.35, 0.35, 100)
            path_axis.plot(u_values, c * u_values**2, "k:", label="active manifold")
        path_axis.set_title("Parameter trajectories (thin: seed, thick: mean)")
        path_axis.set_xlabel("u")
        path_axis.set_ylabel("v")
        path_axis.grid(alpha=0.25)
        loss_axis.set_title("Train objective trajectory")
        loss_axis.set_xlabel("Iteration")
        loss_axis.set_ylabel("Train loss")
        loss_axis.grid(alpha=0.25)
        handles, labels = path_axis.get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=2, fontsize="x-small")
        figure.suptitle(TITLES[study])
        figure.tight_layout(rect=(0, 0.12, 1, 0.93))
        path = output_root / f"parameters_{study}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        output_files.append(path)
    return output_files


def generate_full_series_figures(
    run_root="results/final_series_runs",
    selection_path="results/focused_followup/focused_hypothesis_selection.json",
    output_root="results/figures/full_series",
):
    selection = json.loads(
        Path(selection_path).read_text(encoding="utf-8")
    )
    grouped = _selected_runs(run_root, selection)
    for study in TITLES:
        if (study, "SGD") not in grouped:
            raise ValueError(f"selected SGD baseline missing for {study}")

    output_root = Path(output_root)
    metric_files, summaries = _plot_metric_trajectories(grouped, output_root)
    parameter_files = _plot_2d_trajectories(grouped, output_root)
    output_files = metric_files + parameter_files
    manifest = {
        "source_run_root": str(run_root),
        "source_selection": "validation-selected hyperparameters; test used only as outcome",
        "seed_count": len(VISUALIZATION_SEEDS),
        "metric_trajectory_figures": [path.name for path in metric_files],
        "two_dimensional_parameter_trajectory_figures": [
            path.name for path in parameter_files
        ],
        "selected_method_runs_by_study": {
            study: {
                method: len(grouped[(study, method)])
                for method in METHODS
                if (study, method) in grouped
            }
            for study in TITLES
        },
        "metric_summaries": summaries,
    }
    manifest_path = output_root / "visualization_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output_files, manifest_path, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("results/final_series_runs"))
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("results/focused_followup/focused_hypothesis_selection.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/figures/full_series"),
    )
    args = parser.parse_args()
    output_files, manifest_path, manifest = generate_full_series_figures(
        args.run_root,
        args.selection,
        args.output,
    )
    print(json.dumps({
        "figures": [str(path) for path in output_files],
        "manifest": str(manifest_path),
        "selected_method_runs_by_study":
            manifest["selected_method_runs_by_study"],
    }, indent=2))


if __name__ == "__main__":
    main()
