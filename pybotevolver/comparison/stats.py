"""The statistics of a comparison. NumPy only."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np


def _t_within(t: float, df: int) -> float:
    """P(-t < T < t) for Student's t with a whole number of degrees of freedom (Abramowitz & Stegun 26.7.3-4)."""
    a = math.atan(t / math.sqrt(df))
    c2 = math.cos(a) ** 2
    if df % 2:
        term, total = math.cos(a), 0.0
        for k in range(1, df - 1, 2):
            total += term
            term *= c2 * (k + 1) / (k + 2)
        return 2 / math.pi * (a + math.sin(a) * total)
    term, total = 1.0, 0.0
    for k in range(0, df - 1, 2):
        total += term
        term *= c2 * (k + 1) / (k + 2)
    return math.sin(a) * total


def t_quantile(level: float, df: int) -> float:
    """The t for which P(-t < T < t) = ``level``."""
    lo, hi = 0.0, 1.0
    while _t_within(hi, df) < level:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _t_within(mid, df) < level else (lo, mid)
    return (lo + hi) / 2


def mean_interval(x: Sequence[float], level: float = 0.95) -> Tuple[float, float]:
    """Student's t confidence interval of the mean; (nan, nan) for fewer than two values."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return math.nan, math.nan
    half = t_quantile(level, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean() - half), float(x.mean() + half)


def _wins(a: np.ndarray, b: np.ndarray) -> float:
    """How many of the pairs (one of ``a``, one of ``b``) ``a`` wins. A draw counts as half."""
    return float((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum())


def chance_of_winning(a: Sequence[float], b: Sequence[float]) -> float:
    """Vargha and Delaney's A: the chance that a random value of ``a`` is above a random one of ``b``."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return _wins(a, b) / (len(a) * len(b))


def mann_whitney(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided p-value of the Mann-Whitney U test. It is exact, also with ties: it counts in how many of
    the ways to deal the values into two groups the groups differ at least as much as here."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n, both = len(a), np.concatenate([a, b])
    # twice the rank of every value, so that shared ranks are whole numbers too
    ranks = ((both[:, None] > both[None]).sum(1) * 2 + (both[:, None] == both[None]).sum(1) + 1).astype(int)
    ways = np.zeros((n + 1, int(ranks.sum()) + 1))       # ways[k, s]: groups of k values with ranks adding up to s
    ways[0, 0] = 1
    for r in ranks:
        ways[1:, r:] += ways[:-1, :-r].copy()
    middle = n * (len(both) + 1)                          # what the ranks of a add up to on average
    far = np.abs(np.arange(ways.shape[1]) - middle) >= abs(int(ranks[:n].sum()) - middle)
    return float(min(1.0, ways[n, far].sum() / ways[n].sum()))


def holm(p: Sequence[float]) -> List[float]:
    """p-values corrected for having made several tests (Holm's method)."""
    p = np.asarray(p, dtype=float)
    out = np.empty(len(p))
    highest = 0.0
    for k, i in enumerate(np.argsort(p, kind="stable")):
        highest = max(highest, min(1.0, float(p[i]) * (len(p) - k)))
        out[i] = highest
    return out.tolist()


def smallest_p(n: int, m: int, tests: int = 1) -> float:
    """The smallest p-value that ``n`` against ``m`` runs can give, when ``tests`` pairs are tested."""
    return min(1.0, 2 * tests / math.comb(n + m, n))


def runs_needed(tests: int = 1, alpha: float = 0.05) -> int:
    """The fewest runs of each method with which a difference can be significant at all."""
    n = 2
    while smallest_p(n, n, tests) >= alpha:
        n += 1
    return n
