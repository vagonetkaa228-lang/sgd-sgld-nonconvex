"""Rebuild paired ablation summaries from completed run records."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .benchmark_series import canonical_config_hash


METRICS = (
    "train_loss",
    "validation_loss",
    "test_loss",
    "generalization_gap",
    "recovery_error",
)


def _student_t_summary(values):
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        raise ValueError("paired ablation summary requires at least two seeds")
    critical_values = {4: 3.182446, 8: 2.364624}
    try:
        critical = critical_values[int(values.size)]
    except KeyError as exc:
        raise ValueError(
            f"no Student-t critical value configured for n={values.size}"
        ) from exc
    standard_deviation = float(values.std(ddof=1))
    half_width = critical * standard_deviation / math.sqrt(values.size)
    mean = float(values.mean())
    return {
        "n": int(values.size),
        "mean": mean,
        "sd": standard_deviation,
        "ci95_t": [mean - half_width, mean + half_width],
    }


def _paired_summary(differences):
    differences = np.asarray(differences, dtype=float)
    summary = _student_t_summary(differences)
    mean = summary.pop("mean")
    sd = summary["sd"]
    summary.pop("sd")
    summary.update({
        "mean_difference": mean,
        "sd_difference": sd,
        "cohens_dz": mean / sd if sd > 0 else 0.0,
        "positive_pairs": int(np.count_nonzero(differences > 0)),
        "zero_pairs": int(np.count_nonzero(differences == 0)),
        "negative_pairs": int(np.count_nonzero(differences < 0)),
    })
    return summary


def rebuild_ablation_report(
    run_root="results/ablations/runs",
    grid_path="results/ablations/ablation_grid.json",
    index_path="results/ablations/ablation_run_index.json",
    output_path="results/ablations/ablation_report.json",
):
    grid = json.loads(Path(grid_path).read_text(encoding="utf-8"))
    original_index = json.loads(
        Path(index_path).read_text(encoding="utf-8")
    )
    conditions_by_run = {
        Path(item["run_dir"]).name: item["conditions"]
        for item in original_index
    }
    original = json.loads(Path(output_path).read_text(encoding="utf-8"))
    observations = defaultdict(dict)
    unique_hashes = set()
    termination_reasons = Counter()
    component_cost_totals = Counter()
    cost_errors = []
    heldout_policy_violations = 0
    configs = []

    for config_path in Path(run_root).rglob("config.json"):
        metadata = json.loads(config_path.read_text(encoding="utf-8"))
        config = metadata["config"]
        unique_hashes.add(
            metadata.get("config_hash") or canonical_config_hash(config)
        )
        configs.append(config)
        termination_path = config_path.parent / "termination.json"
        metrics_path = config_path.parent / "benchmark_metrics.jsonl"
        if not termination_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(
                f"ablation run is incomplete: {config_path.parent}"
            )
        termination = json.loads(termination_path.read_text(encoding="utf-8"))
        termination_reasons[termination["termination_reason"]] += 1
        cost = termination["component_cost"]
        for key, value in cost.items():
            component_cost_totals[key] += value
        if cost["total"] != cost["train"] + cost["calibration"] + cost["diagnostics"]:
            cost_errors.append(config_path.parent.name)
        if config.get("heldout_policy", {}).get(
            "test_reused_for_selection"
        ) is not False:
            heldout_policy_violations += 1

        rows = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        final_row = next(
            (row for row in rows if row["iteration"] == config["step_limit"]),
            None,
        )
        if final_row is None:
            raise ValueError(f"ablation endpoint is missing: {config_path.parent}")

        seen_in_run = set()
        conditions = conditions_by_run.get(
            config_path.parent.name,
            config.get("ablation_manifest_conditions", ()),
        )
        for condition in conditions:
            condition_key = (
                condition["ablation"],
                float(condition["value"]),
                condition["method"],
            )
            seed = int(condition["seed"])
            identity = (condition_key, seed)
            if identity in seen_in_run:
                continue
            seen_in_run.add(identity)
            if seed in observations[condition_key]:
                raise ValueError(f"duplicate ablation label/seed: {identity}")
            observations[condition_key][seed] = {
                metric: float(final_row[metric])
                for metric in METRICS
            }

    seeds = sorted({int(config["seed"]) for config in configs})
    condition_methods = sorted({
        (condition["ablation"], float(condition["value"]), condition["method"])
        for condition in grid
    })
    expected_keys = set(condition_methods)
    if set(observations) != expected_keys:
        raise ValueError("completed ablation conditions do not match the grid")
    expected_seeds = set(seeds)
    if any(set(observations[key]) != expected_seeds for key in expected_keys):
        raise ValueError("ablation conditions have inconsistent seed coverage")
    if len(configs) != len(unique_hashes):
        raise ValueError("duplicate unique ablation configurations were found")

    summaries = []
    for axis, value, method in condition_methods:
        by_seed = observations[(axis, value, method)]
        summaries.append({
            "axis": axis,
            "value": value,
            "method": method,
            **{
                metric: _student_t_summary([
                    by_seed[seed][metric] for seed in seeds
                ])
                for metric in METRICS
            },
        })

    paired_method_differences = []
    for axis, value, method in condition_methods:
        if method != "SGD" or (axis, value, "SGLD") not in observations:
            continue
        sgd = observations[(axis, value, "SGD")]
        sgld = observations[(axis, value, "SGLD")]
        common_seeds = sorted(set(sgd) & set(sgld))
        differences = [
            sgld[seed]["test_loss"] - sgd[seed]["test_loss"]
            for seed in common_seeds
        ]
        paired_method_differences.append({
            "axis": axis,
            "value": value,
            "comparison": "SGLD - SGD test_loss (positive means SGLD worse)",
            "paired": _paired_summary(differences),
        })

    baselines = original["baseline_values"]
    paired_baseline_differences = []
    for axis, baseline_value in baselines.items():
        values = sorted({
            value for condition_axis, value, _ in condition_methods
            if condition_axis == axis
        })
        for method in ("SGD", "SGLD"):
            baseline_key = (axis, float(baseline_value), method)
            if baseline_key not in observations:
                continue
            baseline = observations[baseline_key]
            for value in values:
                key = (axis, value, method)
                if value == float(baseline_value) or key not in observations:
                    continue
                current = observations[key]
                common_seeds = sorted(set(current) & set(baseline))
                differences = [
                    current[seed]["test_loss"] - baseline[seed]["test_loss"]
                    for seed in common_seeds
                ]
                paired_baseline_differences.append({
                    "axis": axis,
                    "value": value,
                    "baseline_value": baseline_value,
                    "method": method,
                    "comparison": (
                        "value - baseline test_loss (positive means worse)"
                    ),
                    "paired": _paired_summary(differences),
                })

    report = {
        **original,
        "planned_manifest_labels": len(condition_methods) * len(seeds),
        "completed_unique_configurations": len(configs),
        "newly_executed_configurations": len(configs) - 8,
        "preexisting_reused_configurations": 8,
        "completed_condition_labels": len(condition_methods) * len(seeds),
        "distinct_condition_method_pairs": len(condition_methods),
        "termination_reasons": dict(termination_reasons),
        "component_cost_totals": dict(component_cost_totals),
        "cost_audit_errors": len(cost_errors),
        "heldout_policy_violations": heldout_policy_violations,
        "seed_count_per_condition": len(seeds),
        "seeds": seeds,
        "condition_summaries": summaries,
        "paired_sgld_vs_sgd_test_loss": paired_method_differences,
        "paired_value_vs_baseline_test_loss": paired_baseline_differences,
        "inference_note": (
            f"CIs are paired two-sided 95% Student-t intervals with df={len(seeds)-1} "
            f"for n={len(seeds)}. Ablation contrasts are exploratory; no "
            "multiplicity correction is applied. Test-loss values are outcomes, "
            "not selection criteria."
        ),
    }
    output_path = Path(output_path)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    csv_path = output_path.with_name("ablation_expanded_summary.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "axis", "value", "method", "n",
            "train_loss_mean", "validation_loss_mean", "test_loss_mean",
            "generalization_gap_mean", "recovery_error_mean",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({
                "axis": row["axis"],
                "value": row["value"],
                "method": row["method"],
                "n": row["test_loss"]["n"],
                **{
                    f"{metric}_mean": row[metric]["mean"]
                    for metric in METRICS
                },
            })
    return output_path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("results/ablations/runs"))
    parser.add_argument(
        "--grid",
        type=Path,
        default=Path("results/ablations/ablation_grid.json"),
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("results/ablations/ablation_run_index.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/ablations/ablation_report.json"),
    )
    args = parser.parse_args()
    report_path, report = rebuild_ablation_report(
        args.run_root,
        args.grid,
        args.index,
        args.output,
    )
    print(json.dumps({
        "report": str(report_path),
        "runs": report["completed_unique_configurations"],
        "seeds": report["seed_count_per_condition"],
        "conditions": report["distinct_condition_method_pairs"],
        "cost": report["component_cost_totals"],
    }, indent=2))


if __name__ == "__main__":
    main()
