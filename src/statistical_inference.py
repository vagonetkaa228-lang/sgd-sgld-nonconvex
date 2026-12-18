"""Small-sample paired differences and censor-aware escape summaries."""

import json
import math
from pathlib import Path

import numpy as np


def bootstrap_mean_ci(values, *, confidence=0.95, replicates=2000, seed=2026):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("bootstrap values must be a nonempty finite vector")
    if replicates < 100:
        raise ValueError("replicates must be at least 100")
    rng = np.random.default_rng(seed)
    bootstrap_means = rng.choice(
        values,
        size=(replicates, values.size),
        replace=True,
    ).mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(bootstrap_means, [alpha, 1 - alpha])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap_difference(
    left_by_seed,
    right_by_seed,
    *,
    confidence=0.95,
    replicates=2000,
    seed=2026,
):
    """Paired differences right-left for seeds common to both conditions."""
    common = sorted(set(left_by_seed) & set(right_by_seed))
    if not common:
        raise ValueError("no common seeds for paired comparison")
    differences = np.asarray([
        right_by_seed[s] - left_by_seed[s]
        for s in common
    ], dtype=float)
    mean, low, high = bootstrap_mean_ci(
        differences,
        confidence=confidence,
        replicates=replicates,
        seed=seed,
    )
    return {
        "pair_count": len(common),
        "mean_difference": mean,
        "ci95_low": low,
        "ci95_high": high,
    }


def km_escape_probability(observations):
    """Simple Kaplan-Meier point estimate for component-cost escape.

    Each observation is (cost_or_none, observed). None denotes censoring at
    the run's final observed cost. This implementation is suitable for
    reporting escape probability at fixed cost checkpoints.
    """
    observations = list(observations)
    if not observations:
        return []
    normalized = []
    maximum = 0
    for cost, observed in observations:
        if cost is not None:
            if type(cost) is not int or cost < 0:
                raise ValueError("cost must be a nonnegative integer")
            maximum = max(maximum, cost)
        if type(observed) is not bool:
            raise ValueError("observed must be boolean")
        normalized.append((cost, observed))
    if maximum == 0:
        return normalized

    survival = 1.0
    checkpoints = []
    for cost in sorted(set(c for c, _ in normalized if c is not None)):
        at_risk = sum(
            1 for c, _ in normalized
            if c is None or c >= cost
        )
        events = sum(
            1 for c, observed in normalized
            if c == cost and observed
        )
        if at_risk:
            survival *= 1 - events / at_risk
        checkpoints.append({
            "cost": cost,
            "escape_probability": 1 - survival,
        })
    return checkpoints


def build_paired_report(root, *, metric, method_left, method_right,
                        benchmark="small_relu", iteration=None):
    root = Path(root)
    left = {}
    right = {}
    for path in root.rglob("benchmark_metrics.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["benchmark"] != benchmark:
                continue
            if iteration is not None and row["iteration"] != iteration:
                continue
            if row["method"] == method_left:
                left[row["seed"]] = row[metric]
            elif row["method"] == method_right:
                right[row["seed"]] = row[metric]
    return paired_bootstrap_difference(left, right)


def build_escape_summary(root):
    """Summarize first productive exit and censor reasons for benchmark runs."""
    root = Path(root)
    rows = []
    for termination_path in root.rglob("termination.json"):
        run_dir = termination_path.parent
        config_path = run_dir / "config.json"
        if not config_path.is_file():
            continue
        metadata = json.loads(config_path.read_text(encoding="utf-8"))
        config = metadata["config"]
        termination = json.loads(termination_path.read_text(encoding="utf-8"))
        productive = termination.get("productive_exit", {})
        cost = termination.get("component_cost", {})
        rows.append({
            "benchmark": config["benchmark"],
            "method": config["method"],
            "seed": config["seed"],
            "termination_reason": termination["termination_reason"],
            "escape_observed": productive.get("event_observed", False),
            "escape_iteration": productive.get("first_detection_iteration"),
            "component_cost": cost,
        })
    return rows


def censor_summary(root):
    """Aggregate step-limit and component-budget censoring by method."""
    rows = build_escape_summary(root)
    summary = {}
    for row in rows:
        key = (row["benchmark"], row["method"])
        if key not in summary:
            summary[key] = {
                "benchmark": row["benchmark"],
                "method": row["method"],
                "total_runs": 0,
                "escape_observed": 0,
                "step_limit": 0,
                "component_budget": 0,
                "nonfinite_state": 0,
                "nonfinite_objective": 0,
                "diverged": 0,
                "technical_failure": 0,
            }
        item = summary[key]
        item["total_runs"] += 1
        item["escape_observed"] += int(row["escape_observed"])
        reason = row["termination_reason"]
        if reason in item:
            item[reason] += 1
    return list(summary.values())


def paired_effect_size(left_by_seed, right_by_seed):
    """Cohen dz and paired mean difference for common seeds."""
    common = sorted(set(left_by_seed) & set(right_by_seed))
    if not common:
        raise ValueError("no common seeds for paired effect size")
    left = np.asarray([left_by_seed[seed] for seed in common], dtype=float)
    right = np.asarray([right_by_seed[seed] for seed in common], dtype=float)
    differences = right - left
    mean_difference = float(differences.mean())
    standard_deviation = float(differences.std(ddof=1)) if differences.size > 1 else 0.0
    cohen_dz = (
        mean_difference / standard_deviation
        if standard_deviation > 0
        else 0.0
    )
    return {
        "pair_count": len(common),
        "mean_difference": mean_difference,
        "cohen_dz": cohen_dz,
    }


def paired_permutation_pvalue(differences):
    """Exact two-sided paired sign-flip p-value for at most 16 pairs."""
    differences = np.asarray(differences, dtype=float)
    if (differences.ndim != 1 or differences.size == 0
            or not np.isfinite(differences).all()):
        raise ValueError("paired differences must be a nonempty finite vector")
    if differences.size > 16:
        raise ValueError("exact paired permutation supports at most 16 pairs")
    signs = np.asarray([
        [1.0 if mask & (1 << index) else -1.0
         for index in range(differences.size)]
        for mask in range(1 << differences.size)
    ])
    observed = abs(float(np.mean(differences)))
    permuted = np.abs(np.mean(signs * differences, axis=1))
    tolerance = np.finfo(float).eps * max(1.0, observed) * 8
    return float(np.mean(permuted >= observed - tolerance))


def holm_adjust(p_values):
    """Holm step-down correction, preserving input order."""
    p_values = list(p_values)
    if not p_values:
        return []
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted
