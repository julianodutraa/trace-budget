"""Sampling policies. Each returns an inclusion probability per trace.

Returning probabilities (instead of a keep or drop decision) is the point of
the design: the store records ``p`` next to every kept trace, which is what
makes the dashboards computed from the sample unbiased.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseline import StratumBaseline
from .generator import N_STRATA, Window


def solve_budget(score: np.ndarray, floor: np.ndarray, budget: float,
                 iters: int = 60) -> np.ndarray:
    """Find c so that sum(clip(c * score, floor, 1)) equals ``budget``.

    The map c -> sum(clip(c * s, floor, 1)) is continuous and non decreasing,
    so bisection converges. If the floors alone exceed the budget they are
    scaled down proportionally (every probability stays strictly positive).
    """
    floor = np.minimum(floor, 1.0)
    n = score.size
    if budget >= n:
        return np.ones(n)
    fsum = floor.sum()
    if fsum >= budget:
        return floor * (budget / fsum)
    lo, hi = 0.0, 1.0 / max(score.min(), 1e-12)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.clip(mid * score, floor, 1.0).sum() < budget:
            lo = mid
        else:
            hi = mid
    return np.clip(hi * score, floor, 1.0)


class Policy:
    name = "policy"

    def probabilities(self, w: Window, budget: float) -> np.ndarray:
        raise NotImplementedError

    def observe(self, w: Window, kept: np.ndarray, p: np.ndarray) -> None:
        """Called with the kept traces after each window (default: stateless)."""


class Uniform(Policy):
    """Head style probabilistic sampling at the budget rate."""

    name = "uniform"

    def probabilities(self, w, budget):
        return np.full(len(w), budget / len(w))


@dataclass
class TailRule(Policy):
    """The common collector configuration: keep every error, keep every trace
    slower than a global threshold, fill the rest of the budget at random.

    ``threshold_ms`` and ``fill`` are calibrated once on steady traffic. With
    ``capped=True`` all probabilities are scaled down in any window where the
    rule would exceed the budget (a rate limiter that records its scaling).
    """

    threshold_ms: float
    fill: float
    capped: bool = False

    @property
    def name(self):  # type: ignore[override]
        return "tail_rule_capped" if self.capped else "tail_rule"

    def probabilities(self, w, budget):
        hit = w.error | (w.latency_ms > self.threshold_ms)
        p = np.where(hit, 1.0, self.fill)
        if self.capped and p.sum() > budget:
            p = p * (budget / p.sum())
        return p

    @staticmethod
    def calibrate(w: Window, budget: float, rule_share: float = 0.5) -> "TailRule":
        """Pick the threshold so rule hits use ``rule_share`` of the budget."""
        n = len(w)
        target_hits = rule_share * budget
        ok_lat = np.sort(w.latency_ms[~w.error])[::-1]
        room = max(int(target_hits - w.error.sum()), 1)
        threshold = float(ok_lat[min(room, ok_lat.size - 1)])
        hits = (w.error | (w.latency_ms > threshold)).sum()
        fill = max(budget - hits, 0.0) / max(n - hits, 1)
        return TailRule(threshold_ms=threshold, fill=fill)


class Surprise(Policy):
    """Budgeted importance sampling driven by an online anomaly model.

    score_i = 1 + alpha * error_i + beta * max(0, z_i - z0)

    where z_i is the latency surprise of trace i relative to the baseline of
    its own stratum. Probabilities are clip(c * score, floor, 1) with c solved
    per window so the expected number kept equals the budget exactly. The
    floor guarantees every stratum at least ``min_per_stratum`` expected kept
    traces per window and every trace a strictly positive probability, which
    is what keeps the Horvitz Thompson estimators unbiased.

    With ``canary_vs_stable=True`` (the default) a canary trace is scored
    against the baseline of the stable build of its endpoint. Scoring it
    against its own stratum lets the online model absorb a regression shipped
    with the canary within one decision window (measured in eval/).
    """

    def __init__(self, alpha: float = 30.0, beta: float = 15.0, z0: float = 1.0,
                 min_per_stratum: float = 3.0, global_floor_frac: float = 0.15,
                 weighted_baseline: bool = True, oracle: bool = False,
                 canary_vs_stable: bool = True, name: str | None = None):
        self.alpha, self.beta, self.z0 = alpha, beta, z0
        self.min_per_stratum = min_per_stratum
        self.global_floor_frac = global_floor_frac
        self.oracle = oracle
        self.canary_vs_stable = canary_vs_stable
        self.baseline = StratumBaseline(N_STRATA, weighted=weighted_baseline)
        if name:
            self.name = name
        elif oracle:
            self.name = "surprise_oracle_baseline"
        elif not canary_vs_stable:
            self.name = "surprise_self_baseline"
        else:
            self.name = "surprise" if weighted_baseline else "surprise_unweighted_baseline"

    def score(self, w: Window) -> np.ndarray:
        ref = w.stratum
        if self.canary_vs_stable:
            # a canary is judged against the stable build of the same endpoint,
            # so a regression shipped with the canary can never become "normal"
            ref = w.endpoint * 2
        z = self.baseline.zscore(ref, np.log(w.latency_ms))
        return 1.0 + self.alpha * w.error + self.beta * np.maximum(0.0, z - self.z0)

    def probabilities(self, w, budget):
        n = len(w)
        counts = np.bincount(w.stratum, minlength=N_STRATA).astype(float)
        strat_floor = np.minimum(1.0, self.min_per_stratum / np.maximum(counts, 1.0))
        floor = np.maximum(strat_floor[w.stratum], self.global_floor_frac * budget / n)
        return solve_budget(self.score(w), floor, budget)

    def observe(self, w, kept, p):
        if self.oracle:
            # upper bound: the model sees every trace, not only the sample
            self.baseline.update(w.stratum, np.log(w.latency_ms), np.ones(len(w)), w.error)
        else:
            self.baseline.update(w.stratum[kept], np.log(w.latency_ms[kept]), p[kept],
                                 w.error[kept])
