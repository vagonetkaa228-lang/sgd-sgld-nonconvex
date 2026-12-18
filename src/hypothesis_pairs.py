"""Paired H3/H4/H5 validation helpers."""

import argparse
import json
from pathlib import Path

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairedComparison:
    hypothesis: str
    pair_count: int
    mean_difference: float
    ci95_low: float
    ci95_high: float


def paired_bootstrap_comparison(
    left_by_seed,
    right_by_seed,
    *,
    hypothesis,
    replicates=2000,
    seed=2026,
):
    common = sorted(set(left_by_seed) & set(right_by_seed))
    if not common:
        raise ValueError("no common seeds")
    differences = np.asarray([
        right_by_seed[key] - left_by_seed[key]
        for key in common
    ], dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("paired differences must be finite")
    rng = np.random.default_rng(seed)
    bootstraps = rng.choice(
        differences,
        size=(replicates, differences.size),
        replace=True,
    ).mean(axis=1)
    low, high = np.quantile(bootstraps, [0.025, 0.975])
    return PairedComparison(
        hypothesis=hypothesis,
        pair_count=len(common),
        mean_difference=float(differences.mean()),
        ci95_low=float(low),
        ci95_high=float(high),
    )


def h3_schedule_comparison(
    constant_by_seed,
    early_schedule_by_seed,
) -> PairedComparison:
    return paired_bootstrap_comparison(
        constant_by_seed,
        early_schedule_by_seed,
        hypothesis="H3_equal_energy_schedule",
    )


def h4_anisotropic_comparison(
    isotropic_by_seed,
    anisotropic_by_seed,
) -> PairedComparison:
    return paired_bootstrap_comparison(
        isotropic_by_seed,
        anisotropic_by_seed,
        hypothesis="H4_trace_matched_anisotropic",
    )


def h5_rho_transfer_comparison(
    source_rho_by_seed,
    target_rho_by_seed,
) -> PairedComparison:
    """Compare source rho quality loss with rho transferred across batch size."""
    return paired_bootstrap_comparison(
        source_rho_by_seed,
        target_rho_by_seed,
        hypothesis="H5_rho_transfer",
    )


def build_hypothesis_report(root, *, benchmark="robust_phase_retrieval",
                            iteration=200):
    root = Path(root)
    observations = {}
    for config_path in root.rglob("config.json"):
        try:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            config = metadata["config"]
            if config.get("benchmark") != benchmark:
                continue
            method = config["method"]
            seed = config["seed"]
            batch_size = config["batch_size"]
            relative_rho = config.get("relative_intensity")
            temperature = config.get("temperature")
            metrics_path = config_path.parent / "benchmark_metrics.jsonl"
            if not metrics_path.is_file():
                continue
            selected = None
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["iteration"] == iteration:
                    selected = row
            if selected is None:
                continue
            key = (
                method,
                batch_size,
                temperature,
                relative_rho,
            )
            observations.setdefault(key, {})[seed] = selected["test_loss"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            continue

    results = []
    for batch_size in sorted({
        key[1] for key in observations
    }):
        fixed = next((
            observations[key] for key in observations
            if key[0] == "SGLD"
            and key[1] == batch_size
            and key[2] == 0.001
        ), None)
        scheduled = next((
            observations[key] for key in observations
            if key[0] == "SGLD_EARLY_SCHEDULE"
            and key[1] == batch_size
            and key[2] == 0.001
        ), None)
        if fixed is not None and scheduled is not None:
            comparison = h3_schedule_comparison(fixed, scheduled)
            results.append({
                "hypothesis": "H3",
                "batch_size": batch_size,
                **comparison.__dict__,
            })

        isotropic = next((
            observations[key] for key in observations
            if key[0] == "SGLD"
            and key[1] == batch_size
            and key[2] == 0.001
        ), None)
        anisotropic = next((
            observations[key] for key in observations
            if key[0] == "ANISOTROPIC_TRACE_MATCHED"
            and key[1] == batch_size
        ), None)
        if isotropic is not None and anisotropic is not None:
            comparison = h4_anisotropic_comparison(isotropic, anisotropic)
            results.append({
                "hypothesis": "H4",
                "batch_size": batch_size,
                **comparison.__dict__,
            })

        source = next((
            observations[key] for key in observations
            if key[0] == "SGD_RELATIVE_ISOTROPIC"
            and key[1] == batch_size
            and key[3] == 0.5
        ), None)
        target = next((
            observations[key] for key in observations
            if key[0] == "SGD_RELATIVE_ISOTROPIC"
            and key[3] == 1.0
        ), None)
        if source is not None and target is not None:
            comparison = h5_rho_transfer_comparison(source, target)
            results.append({
                "hypothesis": "H5",
                "batch_size": batch_size,
                **comparison.__dict__,
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("results/runs"))
    parser.add_argument("--output", type=Path, default=Path("results/hypothesis_pairs"))
    parser.add_argument("--benchmark", default="robust_phase_retrieval")
    parser.add_argument("--iteration", type=int, default=200)
    args = parser.parse_args()
    report = build_hypothesis_report(
        args.root,
        benchmark=args.benchmark,
        iteration=args.iteration,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "paired_hypothesis_report.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"comparisons": len(report), "report": str(path)}, indent=2))


if __name__ == "__main__":
    main()
