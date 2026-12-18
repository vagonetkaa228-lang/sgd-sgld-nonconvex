"""Run and summarize a fixed-seed 2-D saddle pilot series."""

import argparse
import json
from pathlib import Path

import yaml

from .train import expand_grid, pilot_components, run_one


def summarize_run(run_dir: Path) -> dict:
    rows = [
        json.loads(line)
        for line in (run_dir / "saddle_measurements.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    metadata = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    terminal = rows[-1]
    summary = {
        "experiment_id": metadata["experiment_id"],
        "run_dir": str(run_dir),
        "method": config["method"],
        "seed": config["seed"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "temperature": config.get("temperature"),
        "termination_reason": terminal["termination_reason"],
    }
    for name in ("geo", "tan", "good"):
        event = terminal["events"][name]
        detection = event["first_detection"]
        summary[name] = None if detection is None else detection["iteration"]
    return summary


def run_pilot_series(config_path: str | Path, output_root: str | Path = "results/runs") -> list[dict]:
    config_path = Path(config_path)
    output_root = Path(output_root)
    grid = expand_grid(yaml.safe_load(config_path.read_text(encoding="utf-8")))

    summaries = []
    for config in grid:
        pilot_components(config)
        summaries.append(summarize_run(run_one(config, output_root)))

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "pilot_series_summary.json"
    summary_path.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/runs"))
    args = parser.parse_args()
    summaries = run_pilot_series(args.config, args.output)
    print(json.dumps(summaries, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
