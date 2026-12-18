"""Expand and validate the frozen final empirical experiment grid."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import yaml


def expand_final_grid(spec):
    required = {
        "name",
        "seeds",
        "studies",
        "learning_rates",
        "batch_sizes",
        "sgld_temperatures",
        "relative_rhos",
        "measurement_iterations",
        "component_budget",
        "productive_exit",
        "heldout_policy",
        "temperature_schedules",
        "anisotropic_controls",
    }
    if not isinstance(spec, dict) or not required <= set(spec):
        raise ValueError("Final grid is missing required top-level settings")
    if spec["name"] != "final_noise_geometry_grid_v1":
        raise ValueError("Unsupported final grid name")
    seeds = spec["seeds"]
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be unique nonnegative integers")
    for name in ("learning_rates", "batch_sizes", "sgld_temperatures", "relative_rhos"):
        values = spec[name]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{name} must be a nonempty list")
    for learning_rate in spec["learning_rates"]:
        if (type(learning_rate) not in (int, float)
                or not math.isfinite(learning_rate)
                or learning_rate <= 0):
            raise ValueError("learning_rates must be positive finite numbers")
    for batch_size in spec["batch_sizes"]:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_sizes must be positive integers")
    for temperature in spec["sgld_temperatures"]:
        if (type(temperature) not in (int, float)
                or not math.isfinite(temperature)
                or temperature < 0):
            raise ValueError("sgld_temperatures must be finite and nonnegative")
    for rho in spec["relative_rhos"]:
        if (type(rho) not in (int, float)
                or not math.isfinite(rho)
                or rho < 0):
            raise ValueError("relative_rhos must be finite and nonnegative")
    if not isinstance(spec["temperature_schedules"], list) or not spec["temperature_schedules"]:
        raise ValueError("temperature_schedules must be a nonempty list")
    if not isinstance(spec["anisotropic_controls"], list) or not spec["anisotropic_controls"]:
        raise ValueError("anisotropic_controls must be a nonempty list")

    studies = spec["studies"]
    if not isinstance(studies, list) or not studies:
        raise ValueError("studies must be a nonempty list")
    grid = []
    for study in studies:
        if not isinstance(study, dict) or "study" not in study:
            raise ValueError("Invalid study entry")
        study_batch_sizes = study.get("batch_sizes", spec["batch_sizes"])
        if not isinstance(study_batch_sizes, list) or not study_batch_sizes:
            raise ValueError("study batch_sizes must be a nonempty list")
        for learning_rate, batch_size, seed in itertools.product(
            spec["learning_rates"],
            study_batch_sizes,
            seeds,
        ):
            for temperature in (None, *spec["sgld_temperatures"]):
                if temperature is not None:
                    grid.append({
                        **study,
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
                    for schedule in spec["temperature_schedules"]:
                        grid.append({
                            **study,
                            "learning_rate": learning_rate,
                            "batch_size": batch_size,
                            "seed": seed,
                            "method": "SGLD_EARLY_SCHEDULE",
                            "temperature": temperature,
                            "early_fraction": schedule["early_fraction"],
                            "early_multiplier": schedule["early_multiplier"],
                            "control_type": "equal_energy_early_schedule",
                            "measurement_iterations": spec["measurement_iterations"],
                            "component_budget": spec["component_budget"],
                            "productive_exit": spec["productive_exit"],
                            "heldout_policy": spec["heldout_policy"],
                        })
            grid.append({
                **study,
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
                grid.append({
                    **study,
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
            for control in spec["anisotropic_controls"]:
                grid.append({
                    **study,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "seed": seed,
                    "method": "SGD_ISOTROPIC_TRACE_MATCHED",
                    "temperature": None,
                    "isotropic_control": control["name"],
                    "isotropic_target_trace": 1e-3,
                    "control_type": "trace_matched_isotropic",
                    "measurement_iterations": spec["measurement_iterations"],
                    "component_budget": spec["component_budget"],
                    "productive_exit": spec["productive_exit"],
                    "heldout_policy": spec["heldout_policy"],
                })
            grid.append({
                **study,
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
    return grid


def summarize_grid(grid):
    by_study = {}
    by_method = {}
    for row in grid:
        study = row["study"]
        method = row["method"]
        by_study[study] = by_study.get(study, 0) + 1
        by_method[method] = by_method.get(method, 0) + 1
    return {
        "run_count": len(grid),
        "unique_paired_seeds": len({
            (row["study"], row["learning_rate"], row["batch_size"], row["seed"])
            for row in grid
        }),
        "by_study": by_study,
        "by_method": by_method,
    }


def write_grid(grid, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "final_experiment_grid.json"
    json_path.write_text(
        json.dumps(grid, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    csv_path = root / "final_experiment_grid.csv"
    if grid:
        fieldnames = sorted(set().union(*(row.keys() for row in grid)))
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in grid:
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
                        default=Path("results/final_grid"))
    args = parser.parse_args()
    spec = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    grid = expand_final_grid(spec)
    paths = write_grid(grid, args.output)
    print(json.dumps({
        "summary": summarize_grid(grid),
        "artifacts": [str(path) for path in paths],
    }, indent=2))


if __name__ == "__main__":
    main()
