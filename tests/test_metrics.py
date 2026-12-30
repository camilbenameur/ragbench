import math

import pytest

from ragbench import metrics


def test_recall_hit_and_rr():
    ranked = ["a", "b", "c", "d"]
    assert metrics.recall_at_k(ranked, ["c", "z"], 3) == 0.5
    assert metrics.recall_at_k(ranked, ["c", "z"], 2) == 0.0
    assert metrics.hit_at_k(ranked, ["c", "z"], 3) == 1.0
    assert metrics.reciprocal_rank(ranked, ["b"]) == 0.5
    assert metrics.reciprocal_rank(ranked, ["z"]) == 0.0
    assert metrics.reciprocal_rank(ranked, ["d"], k=3) == 0.0


def test_recall_needs_expected():
    with pytest.raises(ValueError):
        metrics.recall_at_k(["a"], [], 1)


def test_percentile():
    assert metrics.percentile([1, 2, 3, 4], 50) == 2.5
    assert metrics.percentile([5], 95) == 5
    assert metrics.percentile([1, 2, 3, 4, 5], 100) == 5
    assert math.isnan(metrics.percentile([], 50))


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    vals = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    lo, hi = metrics.bootstrap_ci(vals, n_boot=2000, seed=1)
    assert (lo, hi) == metrics.bootstrap_ci(vals, n_boot=2000, seed=1)
    assert lo <= 0.7 <= hi
    assert metrics.bootstrap_ci([1.0] * 8, n_boot=500) == (1.0, 1.0)


def test_paired_bootstrap_uses_same_questions():
    # b is a copy of a shifted by +0.2 on every question: the paired difference has no spread,
    # which an unpaired resampling would not give.
    a = [0.0, 1.0, 0.5, 1.0, 0.0, 0.5]
    b = [x + 0.2 for x in a]
    lo, hi = metrics.paired_bootstrap_ci(b, a, n_boot=500, seed=3)
    assert lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    with pytest.raises(ValueError):
        metrics.paired_bootstrap_ci([1.0], [1.0, 2.0])


def test_a_bound_that_is_exactly_zero_is_zero():
    # the differences are -2/3 and +2/3, which floats do not hold as opposites: the mean of a
    # resample that draws both is -6e-17, and at this alpha both bounds are such a resample
    assert metrics.paired_bootstrap_ci([1 / 3, 2 / 3], [1.0, 0.0], alpha=0.6) == (0.0, 0.0)
