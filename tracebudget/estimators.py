"""Design based estimators for metrics computed from a sampled trace store.

Every kept trace carries its inclusion probability ``p``. Weighting each kept
trace by ``1 / p`` (Horvitz and Thompson, 1952) gives unbiased estimates of
population totals no matter how unequal the probabilities are, provided every
trace had ``p > 0``. Ratios such as an error rate use the Hajek form (ratio of
two Horvitz Thompson totals), which is consistent and usually has much lower
variance than the pure HT ratio.
"""

from __future__ import annotations

import numpy as np


def ht_total(values: np.ndarray, p: np.ndarray) -> float:
    """Horvitz Thompson estimate of the population total of ``values``."""
    p = np.asarray(p, dtype=float)
    if np.any(p <= 0):
        raise ValueError("inclusion probabilities must be strictly positive")
    return float(np.sum(np.asarray(values, dtype=float) / p))


def hajek_mean(values: np.ndarray, p: np.ndarray) -> float:
    """Hajek (self normalised) estimate of a population mean or rate."""
    w = 1.0 / np.asarray(p, dtype=float)
    if w.size == 0:
        return float("nan")
    return float(np.sum(w * values) / np.sum(w))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Quantile of the weighted empirical distribution (inverse CDF, left continuous)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan")
    order = np.argsort(values)
    v = values[order]
    cw = np.cumsum(np.asarray(weights, dtype=float)[order])
    idx = int(np.searchsorted(cw, q * cw[-1], side="left"))
    return float(v[min(idx, v.size - 1)])
