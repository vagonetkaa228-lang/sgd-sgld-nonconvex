"""Censor-aware analysis for the focused H1-H5 follow-up series."""

import argparse
import json
import itertools
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .statistical_inference import (
    bootstrap_mean_ci,
    holm_adjust,
    km_escape_probability,
    paired_bootstrap_difference,
    paired_effect_size,
    paired_permutation_pvalue,
)


OLD_SEEDS = (11, 23, 37, 53, 71, 89)
HYPOTHESIS_SEEDS = (
    101, 107, 113, 127, 131, 149,
    157, 163, 167, 173, 179, 181,
)
ALL_SEEDS = OLD_SEEDS + HYPOTHESIS_SEEDS
HORIZON = 500
STUDIES = (
    "smooth_2d_saddle",
    "nonsmooth_2d_saddle_c0",
    "nonsmooth_2d_saddle_c25",
    "robust_phase_retrieval",
    "small_relu",
)


def _read_run(config_path):
    directory = config_path.parent
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    termination_path = directory / "termination.json"
    metrics_path = directory / "benchmark_metrics.jsonl"
    if not termination_path.is_file() or not metrics_path.is_file():
        return None
    termination = json.loads(termination_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "directory": directory,
        "metadata": metadata,
        "config": metadata["config"],
        "termination": termination,
        "rows": rows,
    }


def _load_runs(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"experiment directory does not exist: {root}")
    return [
        run
        for path in root.rglob("config.json")
        if (run := _read_run(path)) is not None
    ]


def _final_row(run):
    return next(
        (row for row in run["rows"] if row["iteration"] == HORIZON),
        run["rows"][-1] if run["rows"] else None,
    )


def _event_info(run):
    termination = run["termination"]
    exit_row = next((
        row for row in run["rows"]
        if row.get("productive_exit", {}).get("first_detection_iteration") is not None
    ), None)
    observed = exit_row is not None
    if observed:
        exit_cost = exit_row["component_cost"]["total"]
        exit_iteration = exit_row["productive_exit"]["first_detection_iteration"]
    else:
        exit_cost = None
        exit_iteration = None
    return {
        "event_observed": observed,
        "event_iteration": exit_iteration,
        "event_cost": exit_cost,
        "censor_cost": termination["component_cost"]["total"],
        "termination_reason": termination["termination_reason"],
    }


def _find_unique(runs, **criteria):
    matches = [
        run for run in runs
        if all(run["config"].get(key) == value for key, value in criteria.items())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one run for {criteria}, found {len(matches)}"
        )
    return matches[0]


def _new_context_runs(run_root, index_path):
    runs = _load_runs(run_root)
    by_hash = {
        run["metadata"].get("config_hash"): run
        for run in runs
    }
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    contexts = defaultdict(list)
    for item in index:
        run = by_hash.get(item["config_hash"])
        if run is None:
            raise ValueError(f"follow-up output missing for hash {item['config_hash']}")
        for context in item["contexts"]:
            contexts[context["hypothesis"]].append((context, run))
    return runs, contexts


def _contrast(left, right, *, seed=2026):
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError("paired contrast has no common seeds")
    differences = np.asarray([right[s] - left[s] for s in common], dtype=float)
    bootstrap = paired_bootstrap_difference(
        left,
        right,
        replicates=5000,
        seed=seed,
    )
    effect = paired_effect_size(left, right)
    p_value, p_value_method = _paired_sign_flip_pvalue(
        differences,
        seed=seed + 1,
    )
    return {
        **bootstrap,
        "ci_method": "paired percentile bootstrap",
        "p_unadjusted": p_value,
        "p_value_method": p_value_method,
        "cohen_dz": effect["cohen_dz"],
        "positive_pairs": int(np.count_nonzero(differences > 0)),
        "zero_pairs": int(np.count_nonzero(differences == 0)),
        "negative_pairs": int(np.count_nonzero(differences < 0)),
        "seed_values": differences.tolist(),
    }


def _contrast_from_differences(differences, *, seed=2026):
    values = np.asarray(differences, dtype=float)
    ci = bootstrap_mean_ci(values, replicates=5000, seed=seed)
    sd = float(values.std(ddof=1)) if values.size > 1 else 0.0
    p_value, p_value_method = _paired_sign_flip_pvalue(
        values,
        seed=seed + 1,
    )
    return {
        "pair_count": int(values.size),
        "mean_difference": float(values.mean()),
        "ci95_low": ci[1],
        "ci95_high": ci[2],
        "ci_method": "paired percentile bootstrap",
        "p_unadjusted": p_value,
        "p_value_method": p_value_method,
        "cohen_dz": float(values.mean() / sd) if sd > 0 else 0.0,
        "positive_pairs": int(np.count_nonzero(values > 0)),
        "zero_pairs": int(np.count_nonzero(values == 0)),
        "negative_pairs": int(np.count_nonzero(values < 0)),
        "seed_values": values.tolist(),
    }


def _holm(rows):
    adjusted = holm_adjust([row["p_unadjusted"] for row in rows])
    for row, p_value in zip(rows, adjusted):
        row["p_holm"] = p_value
        row["significant_holm_0_05"] = p_value < 0.05
    return rows


def _paired_sign_flip_pvalue(differences, *, seed, replicates=100_000):
    differences = np.asarray(differences, dtype=float)
    if differences.size <= 16:
        return paired_permutation_pvalue(differences), "exact sign-flip"
    if (differences.ndim != 1 or differences.size > 64
            or not np.isfinite(differences).all()):
        raise ValueError("paired differences must be a finite vector of at most 64")
    rng = np.random.default_rng(seed)
    signs = rng.integers(
        0,
        2,
        size=(replicates, differences.size),
        dtype=np.int8,
    )
    signs *= 2
    signs -= 1
    observed = abs(float(differences.mean()))
    permuted = np.abs(signs @ differences / differences.size)
    tolerance = np.finfo(float).eps * max(1.0, observed) * 8
    exceedances = int(np.count_nonzero(permuted >= observed - tolerance))
    return (exceedances + 1) / (replicates + 1), (
        f"Monte Carlo sign-flip ({replicates} draws)"
    )


def _existing_selected_runs(runs, study, seed, method, learning_rate,
                            batch_size, *, rho=None, temperature=None):
    criteria = {
        "study": study,
        "seed": seed,
        "method": method,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
    }
    if method == "SGD_RELATIVE_ISOTROPIC":
        criteria["relative_intensity"] = rho
    if method in ("SGLD", "SGLD_EARLY_SCHEDULE"):
        criteria["temperature"] = temperature
    if study == "small_relu":
        criteria.update({"hidden_dim": 8})
    if study == "robust_phase_retrieval":
        criteria["dimension"] = 16
    return _find_unique(runs, **criteria)


def _source_h1_records(main_runs, new_contexts, settings):
    output = defaultdict(dict)
    for context, run in new_contexts["H1"]:
        study = context["study"]
        role = context["role"]
        seed = context["seed"]
        if role == "sgd_baseline":
            label = ("SGD", None)
        elif role == "relative_noise":
            label = ("SGD_RELATIVE_ISOTROPIC", context["rho"])
        else:
            label = ("SGLD", context["temperature"])
        output[(study, label)][seed] = run

    lrs = settings["selected_learning_rates"]
    batches = settings["source_batch_sizes"]
    rhos = (0.25, 0.5, 1.0, 2.0)
    temperatures = (0.0001, 0.001, 0.01)
    for study in STUDIES:
        for seed in OLD_SEEDS:
            output[(study, ("SGD", None))][seed] = _existing_selected_runs(
                main_runs, study, seed, "SGD", lrs[study], batches[study]
            )
            for rho in rhos:
                output[(study, ("SGD_RELATIVE_ISOTROPIC", rho))][seed] = (
                    _existing_selected_runs(
                        main_runs,
                        study,
                        seed,
                        "SGD_RELATIVE_ISOTROPIC",
                        lrs[study],
                        batches[study],
                        rho=rho,
                    )
                )
            for temperature in temperatures:
                output[(study, ("SGLD", temperature))][seed] = (
                    _existing_selected_runs(
                        main_runs,
                        study,
                        seed,
                        "SGLD",
                        lrs[study],
                        batches[study],
                        temperature=temperature,
                    )
                )
    return output


def _h1_report(records):
    summaries = []
    exit_contrasts = []
    risk_contrasts = []
    noise_levels = [
        ("SGD_RELATIVE_ISOTROPIC", value)
        for value in (0.25, 0.5, 1.0, 2.0)
    ] + [("SGLD", value) for value in (0.0001, 0.001, 0.01)]
    for study in STUDIES:
        baseline = records[(study, ("SGD", None))]
        baseline_events = {
            seed: _event_info(run)["event_observed"]
            for seed, run in baseline.items()
        }
        baseline_losses = {
            seed: _final_row(run)["test_loss"]
            for seed, run in baseline.items()
        }
        for method, intensity in noise_levels:
            group = records[(study, (method, intensity))]
            events = {
                seed: _event_info(run)["event_observed"]
                for seed, run in group.items()
            }
            losses = {
                seed: _final_row(run)["test_loss"]
                for seed, run in group.items()
            }
            validation = {
                seed: _final_row(run)["validation_loss"]
                for seed, run in group.items()
            }
            observed_costs = [
                _event_info(run)["event_cost"]
                for run in group.values()
                if _event_info(run)["event_observed"]
            ]
            km = km_escape_probability([
                (
                    info["event_cost"] if info["event_observed"]
                    else info["censor_cost"],
                    info["event_observed"],
                )
                for info in map(_event_info, group.values())
            ])
            summaries.append({
                "study": study,
                "method": method,
                "intensity": intensity,
                "seed_count": len(group),
                "productive_exit_rate": float(np.mean(list(events.values()))),
                "mean_final_validation_loss": float(np.mean(list(validation.values()))),
                "mean_final_test_loss": float(np.mean(list(losses.values()))),
                "median_observed_exit_component_cost": (
                    float(np.median(observed_costs)) if observed_costs else None
                ),
                "censor_aware_escape_curve": km,
                "termination_reasons": dict(
                    Counter(
                        _event_info(run)["termination_reason"]
                        for run in group.values()
                    )
                ),
            })
            exit_comparison = _contrast(
                baseline_events,
                events,
                seed=3100 + len(exit_contrasts),
            )
            exit_contrasts.append({
                "study": study,
                "method": method,
                "intensity": intensity,
                "outcome": "productive_exit_probability_difference_vs_SGD",
                "contrast": exit_comparison,
            })
            risk_comparison = _contrast(
                baseline_losses,
                losses,
                seed=4100 + len(risk_contrasts),
            )
            risk_contrasts.append({
                "study": study,
                "method": method,
                "intensity": intensity,
                "outcome": "final_test_loss_difference_vs_SGD",
                "contrast": risk_comparison,
            })

    _holm([row["contrast"] for row in exit_contrasts])
    _holm([row["contrast"] for row in risk_contrasts])
    optimum_summary = []
    for study in STUDIES:
        options = [row for row in summaries if row["study"] == study]
        highest_exit = max(options, key=lambda row: row["productive_exit_rate"])
        lowest_test = min(options, key=lambda row: row["mean_final_test_loss"])
        optimum_summary.append({
            "study": study,
            "max_observed_exit_setting": {
                "method": highest_exit["method"],
                "intensity": highest_exit["intensity"],
                "exit_rate": highest_exit["productive_exit_rate"],
            },
            "minimum_mean_test_loss_setting_descriptive_only": {
                "method": lowest_test["method"],
                "intensity": lowest_test["intensity"],
                "mean_test_loss": lowest_test["mean_final_test_loss"],
            },
        })
    exit_quality = []
    for study in STUDIES:
        options = [row for row in summaries if row["study"] == study]
        exit_rates = [row["productive_exit_rate"] for row in options]
        test_losses = [row["mean_final_test_loss"] for row in options]
        exit_quality.append({
            "study": study,
            "settings_count": len(options),
            "spearman_rho": _spearman(exit_rates, test_losses),
            "p_unadjusted": _spearman_permutation_pvalue(
                exit_rates,
                test_losses,
            ),
            "association_scope": (
                "exploratory across the fixed noise settings; not causal"
            ),
        })
    _holm(exit_quality)
    return {
        "intensity_summaries": summaries,
        "paired_exit_probability_vs_sgd": exit_contrasts,
        "paired_test_loss_vs_sgd": risk_contrasts,
        "descriptive_exit_vs_test_optima": optimum_summary,
        "exit_quality_associations": exit_quality,
        "interpretation_note": (
            "The minimum test-loss setting is descriptive and is not used for "
            "selection. The productive-exit endpoint retains the frozen absolute "
            "delta=0.02 rule; zero-event groups are reported as such, not redefined. "
            "Exit-quality associations are exploratory and do not imply causation."
        ),
    }


def _h3_report(final_runs, new_contexts, settings):
    lrs = settings["selected_learning_rates"]
    batches = settings["source_batch_sizes"]
    temperatures = settings["selected_temperatures"]
    fixed_runs = {}
    scheduled_runs = {}
    for study in STUDIES:
        for seed in HYPOTHESIS_SEEDS:
            for context, run in new_contexts["H3"]:
                if context["study"] != study or context["seed"] != seed:
                    continue
                if context["role"] == "fixed_schedule_baseline":
                    fixed_runs[(study, seed)] = run
                elif context["role"] == "early_schedule":
                    scheduled_runs[(study, seed)] = run
        for seed in OLD_SEEDS:
            fixed_runs[(study, seed)] = _existing_selected_runs(
                final_runs, study, seed, "SGLD", lrs[study], batches[study],
                temperature=temperatures[study],
            )
            scheduled_runs[(study, seed)] = _existing_selected_runs(
                final_runs, study, seed, "SGLD_EARLY_SCHEDULE", lrs[study],
                batches[study], temperature=temperatures[study],
            )

    test_rows = []
    exit_rows = []
    for study in STUDIES:
        fixed = fixed_runs
        scheduled = scheduled_runs
        fixed_test = {
            seed: _final_row(run)["test_loss"]
            for (name, seed), run in fixed.items() if name == study
        }
        schedule_test = {
            seed: _final_row(run)["test_loss"]
            for (name, seed), run in scheduled.items() if name == study
        }
        row = _contrast(fixed_test, schedule_test, seed=5100 + len(test_rows))
        test_rows.append({"study": study, "outcome": "scheduled_minus_fixed_test_loss", **row})
        fixed_events = {
            seed: float(_event_info(run)["event_observed"])
            for (name, seed), run in fixed.items() if name == study
        }
        schedule_events = {
            seed: float(_event_info(run)["event_observed"])
            for (name, seed), run in scheduled.items() if name == study
        }
        row = _contrast(
            fixed_events,
            schedule_events,
            seed=6100 + len(exit_rows),
        )
        exit_rows.append({
            "study": study,
            "outcome": "scheduled_minus_fixed_productive_exit_probability",
            **row,
        })
    _holm(test_rows)
    _holm(exit_rows)
    return {
        "paired_seed_count_per_study": len(ALL_SEEDS),
        "test_loss": test_rows,
        "productive_exit_probability": exit_rows,
        "selected_settings_source": "validation-only learning rate, source batch size, and SGLD temperature",
    }


def _h5_report(final_runs, new_contexts, settings):
    lrs = settings["selected_learning_rates"]
    batches = settings["source_batch_sizes"]
    temperatures = settings["selected_temperatures"]
    rhos = settings["validation_selected_relative_intensities"]
    rows = []
    for study in STUDIES:
        source = batches[study]
        target = 2 if source == 1 else 16
        left = {}
        right = {}
        details = {}
        for seed in HYPOTHESIS_SEEDS:
            source_rho = source_sgld = target_rho = target_sgld = None
            for context, run in new_contexts["H1"]:
                if context.get("study") != study or context.get("seed") != seed:
                    continue
                if (context["role"] == "relative_noise"
                        and context["rho"] == rhos[study]):
                    source_rho = run
                elif (context["role"] == "fixed_temperature"
                      and context["temperature"] == temperatures[study]):
                    source_sgld = run
            for context, run in new_contexts["H5"]:
                if context["study"] != study or context["seed"] != seed:
                    continue
                if context["role"] == "transferred_rho":
                    target_rho = run
                elif context["role"] == "fixed_temperature_transfer_comparator":
                    target_sgld = run
            if None in (source_rho, source_sgld, target_rho, target_sgld):
                raise ValueError(f"missing new H5 transfer run for {study}, seed {seed}")
            left[seed] = (
                _final_row(target_sgld)["test_loss"]
                - _final_row(source_sgld)["test_loss"]
            )
            right[seed] = (
                _final_row(target_rho)["test_loss"]
                - _final_row(source_rho)["test_loss"]
            )
            details[seed] = {
                "rho_source_loss": _final_row(source_rho)["test_loss"],
                "rho_target_loss": _final_row(target_rho)["test_loss"],
                "sgld_source_loss": _final_row(source_sgld)["test_loss"],
                "sgld_target_loss": _final_row(target_sgld)["test_loss"],
            }
        for seed in OLD_SEEDS:
            source_rho = _existing_selected_runs(
                final_runs, study, seed, "SGD_RELATIVE_ISOTROPIC", lrs[study],
                source, rho=rhos[study],
            )
            source_sgld = _existing_selected_runs(
                final_runs, study, seed, "SGLD", lrs[study], source,
                temperature=temperatures[study],
            )
            target_rho = _existing_selected_runs(
                final_runs, study, seed, "SGD_RELATIVE_ISOTROPIC", lrs[study],
                target, rho=rhos[study],
            )
            target_sgld = _existing_selected_runs(
                final_runs, study, seed, "SGLD", lrs[study], target,
                temperature=temperatures[study],
            )
            left[seed] = (
                _final_row(target_sgld)["test_loss"]
                - _final_row(source_sgld)["test_loss"]
            )
            right[seed] = (
                _final_row(target_rho)["test_loss"]
                - _final_row(source_rho)["test_loss"]
            )
            details[seed] = {
                "rho_source_loss": _final_row(source_rho)["test_loss"],
                "rho_target_loss": _final_row(target_rho)["test_loss"],
                "sgld_source_loss": _final_row(source_sgld)["test_loss"],
                "sgld_target_loss": _final_row(target_sgld)["test_loss"],
            }
        transfer_differences = {
            seed: right[seed] - left[seed]
            for seed in ALL_SEEDS
        }
        contrast = _contrast_from_differences(
            [transfer_differences[seed] for seed in ALL_SEEDS],
            seed=7100 + len(rows),
        )
        rows.append({
            "study": study,
            "source_batch_size": source,
            "target_batch_size": target,
            "validation_selected_rho": rhos[study],
            "validation_selected_temperature": temperatures[study],
            "paired_seed_count": len(ALL_SEEDS),
            "comparison": (
                "(rho target-source test-loss change) - "
                "(SGLD target-source test-loss change); negative favors rho transfer"
            ),
            "contrast": contrast,
            "per_seed_test_losses": details,
        })
    _holm([row["contrast"] for row in rows])
    return {
        "transfer_contrasts": rows,
        "seed_count_per_contrast": len(ALL_SEEDS),
        "interpretation_note": (
            "Source and target hyperparameters are frozen from validation-only "
            "calibration; test loss is used only as the transfer outcome."
        ),
    }


def _mean(values):
    return float(np.mean(np.asarray(values, dtype=float)))


def _spearman(x, y):
    def ranks(values):
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind="mergesort")
        result = np.empty(values.size, dtype=float)
        start = 0
        while start < values.size:
            end = start + 1
            while end < values.size and values[order[end]] == values[order[start]]:
                end += 1
            result[order[start:end]] = (start + end - 1) / 2 + 1
            start = end
        return result
    rx, ry = ranks(x), ranks(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _spearman_permutation_pvalue(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or x.size < 2 or x.size > 8:
        raise ValueError("exact Spearman permutation requires 2-8 paired cells")
    observed = abs(_spearman(x, y))
    if observed == 0:
        return 1.0
    values = [
        abs(_spearman(x, permutation))
        for permutation in itertools.permutations(y.tolist())
    ]
    return float(np.mean(np.asarray(values) >= observed - 1e-12))


def _h2_h4_report(new_contexts):
    grouped = defaultdict(dict)
    for context, run in new_contexts["H2_H4"]:
        width = int(context["value"])
        batch = int(context["batch_size"])
        seed = int(context["seed"])
        method = context["method"]
        final = _final_row(run)
        grouped[(width, batch, seed)][method] = {
            "test_loss": final["test_loss"],
            "validation_loss": final["validation_loss"],
            "displacement": final["unstable_subspace_displacement"],
            "exit": _event_info(run)["event_observed"],
            "exit_cost": _event_info(run)["event_cost"],
            "censor_cost": _event_info(run)["censor_cost"],
            "native_noise_fraction": run["config"]["sgd_unstable_covariance_fraction"],
            "trace": run["config"].get(
                "anisotropic_target_trace",
                run["config"].get("isotropic_target_trace"),
            ),
            "diagnostics_cost": run["termination"]["component_cost"]["diagnostics"],
        }

    comparisons = []
    cell_means = []
    for width in (4, 8, 16):
        for batch in (4, 16):
            per_method = {
                method: {
                    seed: grouped[(width, batch, seed)][method]
                    for seed in HYPOTHESIS_SEEDS
                }
                for method in (
                    "SGD",
                    "SGD_ISOTROPIC_TRACE_MATCHED",
                    "ANISOTROPIC_TRACE_MATCHED",
                )
            }
            native_fraction = _mean([
                per_method["SGD"][seed]["native_noise_fraction"]
                for seed in HYPOTHESIS_SEEDS
            ])
            cell = {
                "hidden_width": width,
                "parameter_dimension": 7 * width + 1,
                "batch_size": batch,
                "seed_count": len(HYPOTHESIS_SEEDS),
                "mean_native_sgd_covariance_fraction_in_unstable_direction":
                    native_fraction,
                "mean_anisotropic_trace": _mean([
                    per_method["ANISOTROPIC_TRACE_MATCHED"][seed]["trace"]
                    for seed in HYPOTHESIS_SEEDS
                ]),
                "mean_diagnostics_component_evals": _mean([
                    per_method["ANISOTROPIC_TRACE_MATCHED"][seed]["diagnostics_cost"]
                    for seed in HYPOTHESIS_SEEDS
                ]),
            }
            for label, method_left, method_right in (
                ("isotropic_minus_sgd", "SGD", "SGD_ISOTROPIC_TRACE_MATCHED"),
                ("anisotropic_minus_isotropic", "SGD_ISOTROPIC_TRACE_MATCHED", "ANISOTROPIC_TRACE_MATCHED"),
            ):
                for metric in ("displacement", "test_loss"):
                    left = {
                        seed: per_method[method_left][seed][metric]
                        for seed in HYPOTHESIS_SEEDS
                    }
                    right = {
                        seed: per_method[method_right][seed][metric]
                        for seed in HYPOTHESIS_SEEDS
                    }
                    contrast = _contrast(
                        left,
                        right,
                        seed=8100 + len(comparisons),
                    )
                    comparisons.append({
                        "comparison": label,
                        "hidden_width": width,
                        "parameter_dimension": 7 * width + 1,
                        "batch_size": batch,
                        "outcome": metric,
                        "contrast": contrast,
                    })
                left_exit = {
                    seed: float(per_method[method_left][seed]["exit"])
                    for seed in HYPOTHESIS_SEEDS
                }
                right_exit = {
                    seed: float(per_method[method_right][seed]["exit"])
                    for seed in HYPOTHESIS_SEEDS
                }
                comparisons.append({
                    "comparison": label,
                    "hidden_width": width,
                    "parameter_dimension": 7 * width + 1,
                    "batch_size": batch,
                    "outcome": "productive_exit_probability",
                    "contrast": _contrast(
                        left_exit,
                        right_exit,
                        seed=8100 + len(comparisons),
                    ),
                })
            cell_means.append({
                **cell,
                "mean_isotropic_minus_sgd_displacement": _mean([
                    per_method["SGD_ISOTROPIC_TRACE_MATCHED"][seed]["displacement"]
                    - per_method["SGD"][seed]["displacement"]
                    for seed in HYPOTHESIS_SEEDS
                ]),
                "mean_anisotropic_minus_isotropic_displacement": _mean([
                    per_method["ANISOTROPIC_TRACE_MATCHED"][seed]["displacement"]
                    - per_method["SGD_ISOTROPIC_TRACE_MATCHED"][seed]["displacement"]
                    for seed in HYPOTHESIS_SEEDS
                ]),
            })

    for comparison in ("isotropic_minus_sgd", "anisotropic_minus_isotropic"):
        for outcome in ("displacement", "test_loss", "productive_exit_probability"):
            _holm([
                row["contrast"] for row in comparisons
                if row["comparison"] == comparison and row["outcome"] == outcome
            ])

    fractions = [
        row["mean_native_sgd_covariance_fraction_in_unstable_direction"]
        for row in cell_means
    ]
    iso_benefits = [
        row["mean_isotropic_minus_sgd_displacement"]
        for row in cell_means
    ]
    aniso_benefits = [
        row["mean_anisotropic_minus_isotropic_displacement"]
        for row in cell_means
    ]
    h2_correlations = [
        {
            "outcome": outcome,
            "spearman_rho": _spearman(fractions, outcome_values),
            "p_unadjusted": _spearman_permutation_pvalue(
                fractions,
                outcome_values,
            ),
        }
        for outcome, outcome_values in (
            ("isotropic_minus_sgd_unstable_displacement", iso_benefits),
            ("anisotropic_minus_isotropic_unstable_displacement", aniso_benefits),
        )
    ]
    _holm(h2_correlations)

    dimension_values = np.asarray([29, 57, 113], dtype=float)
    slope_by_seed = []
    for seed in HYPOTHESIS_SEEDS:
        by_width = []
        for width in (4, 8, 16):
            batch_values = []
            for batch in (4, 16):
                values = grouped[(width, batch, seed)]
                batch_values.append(
                    values["ANISOTROPIC_TRACE_MATCHED"]["displacement"]
                    - values["SGD_ISOTROPIC_TRACE_MATCHED"]["displacement"]
                )
            by_width.append(float(np.mean(batch_values)))
        slope = float(np.polyfit(np.log(dimension_values), by_width, deg=1)[0])
        slope_by_seed.append(slope)
    slope_summary = _contrast_from_differences(slope_by_seed, seed=9100)

    return {
        "benchmark_scope": "small_relu only",
        "new_seed_count": len(HYPOTHESIS_SEEDS),
        "unstable_subspace_rank": 1,
        "parameter_dimensions_by_width": {"4": 29, "8": 57, "16": 113},
        "phase_retrieval_exclusion": (
            "No negative eigenvalue was found in 18 train-only initialization "
            "Hessian checks; no phase-retrieval H2/H4 anisotropic claim is made."
        ),
        "cell_summaries": cell_means,
        "paired_method_comparisons": comparisons,
        "h2_covariance_fraction_associations": h2_correlations,
        "h4_anisotropic_displacement_log_dimension_slope": {
            **slope_summary,
            "seed_slopes": slope_by_seed,
        },
        "multiplicity_note": (
            "Holm correction is applied within each H2/H4 comparison-outcome "
            "family and to the two prespecified H2 association tests."
        ),
    }


def analyze_focused_followup(
    results_root="results",
    followup_root="results/focused_followup",
):
    results_root = Path(results_root)
    followup_root = Path(followup_root)
    selection = json.loads(
        (followup_root / "focused_hypothesis_selection.json")
        .read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (followup_root / "focused_hypothesis_manifest.json")
        .read_text(encoding="utf-8")
    )
    new_runs, contexts = _new_context_runs(
        followup_root / "runs",
        followup_root / "focused_hypothesis_index.json",
    )
    main_runs = _load_runs(results_root / "main_series_runs")
    final_runs = _load_runs(results_root / "final_series_runs")

    manifest_hashes = {
        run["metadata"].get("config_hash")
        for run in new_runs
    }
    expected_hashes = {
        __import__("hashlib").sha256(
            json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False)
            .encode("utf-8")
        ).hexdigest()
        for config in manifest
    }
    if len(new_runs) != len(manifest) or manifest_hashes != expected_hashes:
        raise ValueError("follow-up run outputs do not match the manifest")
    cost_errors = []
    cost_totals = defaultdict(int)
    termination_reasons = defaultdict(int)
    holdout_violations = 0
    for run in new_runs:
        cost = run["termination"]["component_cost"]
        if cost["total"] != cost["train"] + cost["calibration"] + cost["diagnostics"]:
            cost_errors.append(run["directory"].name)
        for key, value in cost.items():
            cost_totals[key] += value
        termination_reasons[run["termination"]["termination_reason"]] += 1
        if run["config"].get("heldout_policy", {}).get(
            "test_reused_for_selection"
        ) is not False:
            holdout_violations += 1
    if cost_errors or holdout_violations:
        raise ValueError("run audit failed")

    h1_records = _source_h1_records(main_runs, contexts, selection)
    report = {
        "seed_plan": {
            "old_seeds": list(OLD_SEEDS),
            "new_seeds": list(HYPOTHESIS_SEEDS),
            "h1_h3_h5_total_paired_seeds": len(ALL_SEEDS),
            "h2_h4_new_paired_seeds": len(HYPOTHESIS_SEEDS),
        },
        "validation_only_selection": {
            "learning_rates": selection["selected_learning_rates"],
            "source_batch_sizes": selection["source_batch_sizes"],
            "temperatures": selection["selected_temperatures"],
            "relative_intensities": selection[
                "validation_selected_relative_intensities"
            ],
        },
        "execution_audit": {
            "manifest_runs": len(manifest),
            "completed_runs": len(new_runs),
            "unique_config_hashes": len(manifest_hashes),
            "termination_reasons": dict(termination_reasons),
            "component_cost_totals": dict(cost_totals),
            "cost_arithmetic_errors": len(cost_errors),
            "heldout_test_policy_violations": holdout_violations,
        },
        "H1": _h1_report(h1_records),
        "H2_H4": _h2_h4_report(contexts),
        "H3": _h3_report(final_runs, contexts, selection),
        "H5": _h5_report(final_runs, contexts, selection),
        "global_inference_policy": {
            "intervals": "paired percentile bootstrap, 5000 resamples",
            "p_values": (
                "exact paired sign-flip for n<=16; Monte Carlo sign-flip "
                "with 100000 draws and plus-one correction for n>16"
            ),
            "multiplicity": "Holm step-down within prespecified hypothesis/endpoint families",
            "test_data": "used only for final outcome evaluation, never for calibration or selection",
        },
    }
    output = followup_root / "focused_hypothesis_report.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--followup-root",
        type=Path,
        default=Path("results/focused_followup"),
    )
    args = parser.parse_args()
    output, report = analyze_focused_followup(
        args.results_root,
        args.followup_root,
    )
    print(json.dumps({
        "report": str(output),
        "completed_runs": report["execution_audit"]["completed_runs"],
        "cost_totals": report["execution_audit"]["component_cost_totals"],
    }, indent=2))


if __name__ == "__main__":
    main()
