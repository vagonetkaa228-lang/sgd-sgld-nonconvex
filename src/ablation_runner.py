"""Bounded executable ablation runner for benchmark axes."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .benchmark_series import run_benchmark


def ablation_config(axis, value, seed, method="SGD"):
    if axis == "relu_hidden_width":
        benchmark = "small_relu"
        extras = {"hidden_dim": int(value)}
    elif axis == "relu_depth":
        benchmark = "small_relu"
        extras = {"hidden_depth": int(value)}
    elif axis == "noise_scale":
        benchmark = "small_relu"
        extras = {"noise_scale": value}
    elif axis == "outlier_fraction":
        benchmark = "small_relu"
        extras = {"outlier_fraction": value}
    elif axis == "phase_retrieval_dimension":
        benchmark = "robust_phase_retrieval"
        extras = {"dimension": int(value)}
    elif axis == "batch_size":
        benchmark = "small_relu"
        extras = {"batch_size": int(value)}
    else:
        raise ValueError(f"unsupported ablation axis: {axis}")
    config = {
        "benchmark": benchmark,
        "input_dim": 5,
        "hidden_dim": 8,
        "hidden_depth": 1,
        "train_samples": 128,
        "test_samples": 64,
        "step_limit": 25,
        "measurement_iterations": [0, 25],
        "learning_rate": 0.01,
        "batch_size": extras.pop("batch_size", 16),
        "noise_scale": 0.05,
        "outlier_fraction": 0.05,
        "outlier_scale": 0.5,
        "huber_delta": 0.10,
        "method": method,
        "seed": seed,
        "heldout_policy": {
            "calibration": "validation_only",
            "final_report": "independent_test",
            "test_reused_for_selection": False,
        },
    }
    config.update(extras)
    if benchmark == "robust_phase_retrieval":
        config.pop("input_dim", None)
        config.pop("hidden_dim", None)
        config.pop("hidden_depth", None)
        config.pop("noise_scale", None)
        config.pop("outlier_fraction", None)
    if method == "SGLD":
        config["temperature"] = 0.001
    return config


def run_ablation_grid(
    axis,
    values,
    *,
    seeds,
    methods=("SGD", "SGLD"),
    output_root,
):
    run_dirs = []
    for value in values:
        for seed in seeds:
            for method in methods:
                config = ablation_config(
                    axis,
                    value,
                    seed,
                    method,
                )
                run_dirs.append(run_benchmark(config, output_root))
    return run_dirs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=[
        "relu_hidden_width",
        "relu_depth",
        "noise_scale",
        "outlier_fraction",
        "phase_retrieval_dimension",
        "batch_size",
    ])
    parser.add_argument("--values", nargs="+", type=float)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23])
    parser.add_argument("--output", type=Path, default=Path("results/ablations/runs"))
    args = parser.parse_args()
    if not args.values:
        parser.error("--values is required")
    run_dirs = run_ablation_grid(
        args.axis,
        args.values,
        seeds=args.seeds,
        output_root=args.output,
    )
    print(json.dumps([str(path) for path in run_dirs], indent=2))


if __name__ == "__main__":
    main()
