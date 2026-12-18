import numpy as np
import pytest

from src.statistical_inference import (
    bootstrap_mean_ci,
    holm_adjust,
    km_escape_probability,
    paired_bootstrap_difference,
    paired_permutation_pvalue,
)


def test_bootstrap_mean_ci_is_seed_reproducible():
    values = np.array([0.1, 0.2, 0.3, 0.4])
    first = bootstrap_mean_ci(values, replicates=500, seed=91)
    second = bootstrap_mean_ci(values, replicates=500, seed=91)
    assert first == second
    assert first[1] <= first[0] <= first[2]


def test_paired_bootstrap_uses_common_seeds():
    left = {11: 0.4, 23: 0.5, 37: 0.6}
    right = {11: 0.3, 23: 0.4, 37: 0.5, 53: 0.1}
    result = paired_bootstrap_difference(
        left,
        right,
        replicates=500,
        seed=101,
    )
    assert result["pair_count"] == 3
    assert result["mean_difference"] == pytest.approx(-0.1)
    assert result["ci95_low"] <= result["mean_difference"]
    assert result["ci95_high"] >= result["mean_difference"]


def test_km_escape_probability_counts_censoring():
    checkpoints = km_escape_probability([
        (10, True),
        (20, True),
        (None, False),
    ])
    assert checkpoints[0]["cost"] == 10
    assert 0 <= checkpoints[0]["escape_probability"] <= 1
    assert checkpoints[-1]["cost"] == 20


def test_paired_sign_flip_and_holm_adjustment():
    assert paired_permutation_pvalue([1.0, 1.0, 1.0]) == pytest.approx(0.25)
    assert paired_permutation_pvalue([0.0, 0.0]) == 1.0
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_exact_paired_sign_flip_rejects_unsupported_inputs():
    with pytest.raises(ValueError, match="nonempty finite"):
        paired_permutation_pvalue([np.nan])
    with pytest.raises(ValueError, match="at most 16"):
        paired_permutation_pvalue(np.ones(17))
