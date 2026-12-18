"""Freeze and index the paired-seed main experimental series."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import yaml


def build_main_series(spec):
    required = {"name", "seeds", "studies", "learning_rates", "batch_sizes",
                "sgld_temperatures", "relative_rhos", "measurement_iterations",
                "component_budget", "productive_exit", "heldout_policy"}
    if not isinstance(spec, dict) or not required <= set(spec):
        raise ValueError("Missing main-series specification")
    seeds = spec["seeds"]
    rows = []
    for study in spec["studies"]:
        main_batch_sizes = study.get(
            "main_series_batch_sizes",
            study.get("batch_sizes", spec["batch_sizes"]),
        )
        study_config = {
            key: value
            for key, value in study.items()
            if key != "main_series_batch_sizes"
        }
        study_config["batch_sizes"] = main_batch_sizes
        for learning_rate, batch_size, seed in itertools.product(
            spec["learning_rates"],
            main_batch_sizes,
            seeds,
        ):
            for temperature in spec["sgld_temperatures"]:
                rows.append({
                    **study_config,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "seed": seed,
                    "method": "SGLD",
                    "temperature": temperature,
                    "control_type": "fixed_temperature",
                    "measurement_iterations": spec["measurement_iterations"],
                    "component_budget": spec["component_budget"],
                    "productive_exit": spec["productive_exit"],
                    "heldout_policy": spec["heldout_policy"],
                })
            rows.append({
                **study_config,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "seed": seed,
                "method": "SGD",
                "temperature": None,
                "control_type": "natural_minibatch",
                "measurement_iterations": spec["measurement_iterations"],
                "component_budget": spec["component_budget"],
                "productive_exit": spec["productive_exit"],
                "heldout_policy": spec["heldout_policy"],
            })
            for rho in spec["relative_rhos"]:
                rows.append({
                    **study_config,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "seed": seed,
                    "method": "SGD_RELATIVE_ISOTROPIC",
                    "relative_intensity": rho,
                    "temperature": None,
                    "control_type": "sgd_relative_trace",
                    "measurement_iterations": spec["measurement_iterations"],
                    "component_budget": spec["component_budget"],
                    "productive_exit": spec["productive_exit"],
                    "heldout_policy": spec["heldout_policy"],
                })
            rows.append({
                **study_config,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "seed": seed,
                "method": "FULL_BATCH_TRACE_MATCHED",
                "temperature": None,
                "control_type": "full_batch_trace_matched",
                "measurement_iterations": spec["measurement_iterations"],
                "component_budget": spec["component_budget"],
                "productive_exit": spec["productive_exit"],
                "heldout_policy": spec["heldout_policy"],
            })
    if len(rows) != 2430:
        raise ValueError(f"Main series cardinality mismatch: {len(rows)} != 2430")
    return rows


def write_main_series(rows, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "main_paired_series.json"
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    csv_path = root / "main_paired_series.csv"
    if rows:
        fieldnames = sorted(set().union(*(row.keys() for row in rows)))
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                })
    else:
        csv_path.write_text("", encoding="utf-8")
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path,
                        default=Path("configs/final_experiment_grid.yaml"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/main_paired_series"))
    args = parser.parse_args()
    spec = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows = build_main_series(spec)
    paths = write_main_series(rows, args.output)
    print(json.dumps({
        "run_count": len(rows),
        "artifacts": [str(path) for path in paths],
    }, indent=2))


if __name__ == "__main__":
    main()
