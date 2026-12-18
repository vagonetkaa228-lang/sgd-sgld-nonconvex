from src.focused_hypothesis_analysis import (
    _paired_sign_flip_pvalue,
    _spearman,
    _spearman_permutation_pvalue,
)


def test_spearman_permutation_detects_perfect_monotonic_association():
    values = [1, 2, 3, 4, 5, 6]

    assert _spearman(values, values) == 1.0
    assert _spearman_permutation_pvalue(values, values) < 0.05


def test_spearman_permutation_handles_constant_values():
    assert _spearman([1, 1, 1], [1, 2, 3]) == 0.0
    assert _spearman_permutation_pvalue([1, 1, 1], [1, 2, 3]) == 1.0


def test_sign_flip_switches_to_reproducible_monte_carlo_for_large_pairs():
    first = _paired_sign_flip_pvalue([1.0] * 18, seed=7, replicates=10000)
    second = _paired_sign_flip_pvalue([1.0] * 18, seed=7, replicates=10000)

    assert first == second
    assert first[1] == "Monte Carlo sign-flip (10000 draws)"
    assert 0 < first[0] < 0.05
