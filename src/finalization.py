"""Final ablation, reproducibility and report artifacts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ABLATION_AXES = {
    "relu_hidden_width": [4, 8, 16],
    "relu_depth": [1, 2],
    "noise_scale": [0.0, 0.02, 0.05, 0.10],
    "outlier_fraction": [0.0, 0.05, 0.10, 0.20],
    "phase_retrieval_dimension": [8, 16, 32],
    "batch_size": [1, 4, 16],
}


def build_ablation_grid(seeds=(11, 23, 37, 53)):
    rows = []
    for axis, values in ABLATION_AXES.items():
        for value in values:
            for seed in seeds:
                rows.append({
                    "ablation": axis,
                    "value": value,
                    "seed": seed,
                    "method": "SGD",
                })
                rows.append({
                    "ablation": axis,
                    "value": value,
                    "seed": seed,
                    "method": "SGLD",
                    "temperature": 0.001,
                })
    return rows


def build_reproducibility_manifest(
    *,
    seeds=(11, 23, 37, 53),
    repetitions=(1, 2),
):
    rows = []
    methods = (
        "SGD",
        "SGLD",
        "SGLD_EARLY_SCHEDULE",
        "SGD_ISOTROPIC_TRACE_MATCHED",
        "FULL_BATCH_TRACE_MATCHED",
    )
    studies = (
        "smooth_2d_saddle",
        "nonsmooth_2d_saddle_c0",
        "nonsmooth_2d_saddle_c25",
        "robust_phase_retrieval",
        "small_relu",
    )
    for study, method, seed, repetition in (
        (study, method, seed, repetition)
        for study in studies
        for method in methods
        for seed in seeds
        for repetition in repetitions
    ):
        rows.append({
            "study": study,
            "method": method,
            "seed": seed,
            "repetition": repetition,
            "paired_seed_repeat": True,
        })
    return rows


def audit_runs(root):
    """Audit cost totals and held-out selection policy for existing runs."""
    root = Path(root)
    audits = []
    for config_path in root.rglob("config.json"):
        try:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            config = metadata["config"]
            run_dir = config_path.parent
            benchmark = config.get("benchmark")
            unified_benchmarks = {
                "small_relu",
                "robust_phase_retrieval",
                "smooth_quartic_saddle",
                "nonsmooth_active_manifold",
            }
            if benchmark not in unified_benchmarks:
                continue
            termination_path = run_dir / "termination.json"
            if not termination_path.is_file():
                continue
            termination = json.loads(
                termination_path.read_text(encoding="utf-8")
            )
            cost = termination.get("component_cost", {})
            heldout = config.get("heldout_policy")
            test_reused = (
                heldout is not None
                and heldout.get("test_reused_for_selection") is True
            )
            train_cost = int(cost.get("train", 0))
            calibration_cost = int(cost.get("calibration", 0))
            diagnostics_cost = int(cost.get("diagnostics", 0))
            total_cost = int(cost.get("total", train_cost + calibration_cost + diagnostics_cost))
            recomputed_total = train_cost + calibration_cost + diagnostics_cost
            cost_present = "component_cost" in termination
            heldout_present = heldout is not None
            missing_fields = []
            if not cost_present:
                missing_fields.append("component_cost")
            if not heldout_present:
                missing_fields.append("heldout_policy")
            audits.append({
                "run_dir": str(run_dir),
                "experiment_id": metadata.get("experiment_id"),
                "config_hash": metadata.get("config_hash"),
                "benchmark": config.get("benchmark"),
                "method": config.get("method"),
                "seed": config.get("seed"),
                "test_reused_for_selection": test_reused,
                "cost_total": total_cost,
                "cost_recomputed_total": recomputed_total,
                "cost_consistent": total_cost == recomputed_total,
                "cost_present": cost_present,
                "heldout_policy_present": heldout_present,
                "missing_fields": missing_fields,
                "component_budget": config.get("component_budget"),
                "termination_reason": termination.get("termination_reason"),
            })
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return audits


def write_rows(rows, root, basename):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / f"{basename}.json"
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    csv_path = root / f"{basename}.csv"
    if rows:
        fieldnames = sorted(set().union(*(row.keys() for row in rows)))
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({
                key: json.dumps(value, sort_keys=True)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            } for row in rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    return json_path, csv_path


def build_available_report(root):
    root = Path(root)
    groups = defaultdict(list)
    for path in root.rglob("benchmark_metrics.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (
                row["benchmark"],
                row["method"],
                row["iteration"],
            )
            groups[key].append(row)
    report = []
    for (benchmark, method, iteration), rows in sorted(
        groups.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2]),
    ):
        item = {
            "benchmark": benchmark,
            "method": method,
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
            if any(metric not in row for row in rows):
                continue
            values = np.asarray([row[metric] for row in rows], dtype=float)
            mean = float(values.mean())
            half_width = (
                float(values.std(ddof=1) / np.sqrt(values.size)) * 1.96
                if values.size > 1
                else 0.0
            )
            item[f"{metric}_mean"] = mean
            item[f"{metric}_ci95_low"] = mean - half_width
            item[f"{metric}_ci95_high"] = mean + half_width
        report.append(item)
    return report


def generate_figure(root, output):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required") from exc
    report = build_available_report(root)
    if not report:
        raise ValueError("no benchmark metrics are available")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in sorted({row["method"] for row in report}):
        rows = [row for row in report if row["method"] == method
                and "test_loss_mean" in row]
        if not rows:
            continue
        ax.plot(
            [row["iteration"] for row in rows],
            [row["test_loss_mean"] for row in rows],
            marker="o",
            label=method,
        )
    ax.set_xlabel("iteration")
    ax.set_ylabel("test loss")
    ax.set_title("Available benchmark test-loss trajectories")
    ax.grid(alpha=0.25)
    ax.legend()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ablation_parser = subparsers.add_parser("ablations")
    ablation_parser.add_argument("--output", type=Path,
                                 default=Path("results/ablations"))
    repro_parser = subparsers.add_parser("reproducibility")
    repro_parser.add_argument("--output", type=Path,
                               default=Path("results/reproducibility"))
    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("root", nargs="?", type=Path,
                              default=Path("results/runs"))
    audit_parser.add_argument("--output", type=Path,
                              default=Path("results/audit"))
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("root", nargs="?", type=Path,
                               default=Path("results/runs"))
    report_parser.add_argument("--output", type=Path,
                               default=Path("results/final_report"))
    figure_parser = subparsers.add_parser("figure")
    figure_parser.add_argument("root", nargs="?", type=Path,
                               default=Path("results/runs"))
    figure_parser.add_argument("--output", type=Path,
                               default=Path("results/figures/final_test_loss.png"))

    args = parser.parse_args()
    if args.command == "ablations":
        rows = build_ablation_grid()
        paths = write_rows(rows, args.output, "ablation_grid")
        print(json.dumps({"rows": len(rows), "artifacts":
                          [str(path) for path in paths]}, indent=2))
    elif args.command == "reproducibility":
        rows = build_reproducibility_manifest()
        paths = write_rows(rows, args.output, "key_repeat_manifest")
        print(json.dumps({"rows": len(rows), "artifacts":
                          [str(path) for path in paths]}, indent=2))
    elif args.command == "audit":
        rows = audit_runs(args.root)
        paths = write_rows(rows, args.output, "cost_test_leakage_audit")
        print(json.dumps({"runs": len(rows), "artifacts":
                          [str(path) for path in paths]}, indent=2))
    elif args.command == "report":
        report = build_available_report(args.root)
        paths = write_rows(report, args.output, "final_statistical_report")
        print(json.dumps({"rows": len(report), "artifacts":
                          [str(path) for path in paths]}, indent=2))
    else:
        path = generate_figure(args.root, args.output)
        print(json.dumps({"figure": str(path)}, indent=2))


if __name__ == "__main__":
    main()
