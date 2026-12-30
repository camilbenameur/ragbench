"""Retrieval metrics (article level) and paired bootstrap between modes."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence


def none_if_nan(x: float) -> float | None:
    """For reports: JSON has no NaN, so an undefined figure is written as null."""
    return None if math.isnan(x) else x


def recall_at_k(ranked: Sequence[str], expected: Sequence[str], k: int) -> float:
    """Fraction of the expected articles found in the first k ranked articles."""
    if not expected:
        raise ValueError("recall needs at least one expected id")
    top = set(ranked[:k])
    return sum(1 for e in expected if e in top) / len(expected)


def hit_at_k(ranked: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1.0 if any expected article is in the first k, else 0.0."""
    top = set(ranked[:k])
    return 1.0 if any(e in top for e in expected) else 0.0


def reciprocal_rank(ranked: Sequence[str], expected: Sequence[str], k: int = 10) -> float:
    """1 / rank of the first expected article within the first k (0 when absent)."""
    exp = set(expected)
    for i, a in enumerate(ranked[:k], start=1):
        if a in exp:
            return 1.0 / i
    return 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, p in [0, 100]."""
    if not values:
        return math.nan
    s = sorted(values)
    pos = (len(s) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of `values`."""
    return paired_bootstrap_ci(values, None, n_boot, alpha, seed)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float] | None,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile interval for mean(a - b), resampling *questions* (the same indices for both
    modes, which is what makes the comparison paired). With b=None, the mean of `a`."""
    if b is not None and len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    n = len(a)
    if n == 0:
        return (math.nan, math.nan)
    d = list(a) if b is None else [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(d[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    lo = means[int(n_boot * alpha / 2)]
    hi = means[min(n_boot - 1, int(n_boot * (1 - alpha / 2)))]
    # thirds do not cancel exactly: a bound of 0 would come out as -3e-18 and "exclude" 0
    return (0.0 if abs(lo) < 1e-12 else lo, 0.0 if abs(hi) < 1e-12 else hi)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% by default); (nan, nan) when n == 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
