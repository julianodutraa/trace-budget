"""Run a sampling policy over a scenario and score what the sample can answer."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .estimators import hajek_mean, weighted_quantile
from .generator import (
    INCIDENT_ENDPOINT,
    INCIDENT_WINDOWS,
    N_STRATA,
    REGRESSION_ENDPOINT,
    REGRESSION_START,
    Window,
    generate_window,
)
from .policies import Policy

N_WINDOWS = 48
WINDOW_SIZE = 20_000
BUDGET_FRAC = 0.01
REG_STRATUM = REGRESSION_ENDPOINT * 2 + 1
REG_STABLE = REGRESSION_ENDPOINT * 2
EXPORT_ENDPOINT = 6


@dataclass
class RunLog:
    """Kept traces (with their inclusion probabilities) plus ground truth."""

    kept: list[dict] = field(default_factory=list)
    truth: list[Window] = field(default_factory=list)
    kept_per_window: list[int] = field(default_factory=list)


def run(policy: Policy, scenario: str, seed: int, n_windows: int = N_WINDOWS,
        window_size: int = WINDOW_SIZE, budget_frac: float = BUDGET_FRAC) -> RunLog:
    rng = np.random.default_rng(seed)
    sampler_rng = np.random.default_rng(seed + 7_919)
    log = RunLog()
    budget = budget_frac * window_size
    for t in range(n_windows):
        w = generate_window(rng, window_size, scenario, t)
        p = policy.probabilities(w, budget)
        kept = sampler_rng.random(len(w)) < p
        policy.observe(w, kept, p)
        log.truth.append(w)
        log.kept_per_window.append(int(kept.sum()))
        log.kept.append({
            "t": np.full(kept.sum(), t),
            "stratum": w.stratum[kept],
            "endpoint": w.endpoint[kept],
            "latency_ms": w.latency_ms[kept],
            "error": w.error[kept],
            "p": p[kept],
        })
    return log


def _concat(log: RunLog) -> dict:
    return {k: np.concatenate([d[k] for d in log.kept]) for k in log.kept[0]}


def _truth(log: RunLog) -> dict:
    return {
        "t": np.concatenate([np.full(len(w), i) for i, w in enumerate(log.truth)]),
        "stratum": np.concatenate([w.stratum for w in log.truth]),
        "endpoint": np.concatenate([w.endpoint for w in log.truth]),
        "latency_ms": np.concatenate([w.latency_ms for w in log.truth]),
        "error": np.concatenate([w.error for w in log.truth]),
    }


def score(log: RunLog, scenario: str, budget_frac: float = BUDGET_FRAC) -> dict:
    """Metrics a dashboard and an on call engineer care about."""
    k = _concat(log)
    tr = _truth(log)
    window_size = len(log.truth[0])
    budget = budget_frac * window_size
    w_k = 1.0 / k["p"]

    out: dict = {
        "budget_ratio_mean": float(np.mean(log.kept_per_window) / budget),
        "budget_ratio_max": float(np.max(log.kept_per_window) / budget),
    }

    # per stratum accuracy over the whole run
    p99_err, p50_err, rate_err = [], [], []
    for s in range(N_STRATA):
        m_t = tr["stratum"] == s
        m_k = k["stratum"] == s
        if m_k.sum() < 2:
            p99_err.append(1.0)
            p50_err.append(1.0)
            rate_err.append(abs(tr["error"][m_t].mean()))
            continue
        true99 = np.quantile(tr["latency_ms"][m_t], 0.99)
        true50 = np.quantile(tr["latency_ms"][m_t], 0.50)
        est99 = weighted_quantile(k["latency_ms"][m_k], w_k[m_k], 0.99)
        est50 = weighted_quantile(k["latency_ms"][m_k], w_k[m_k], 0.50)
        p99_err.append(abs(est99 / true99 - 1))
        p50_err.append(abs(est50 / true50 - 1))
        rate_err.append(abs(hajek_mean(k["error"][m_k], k["p"][m_k]) - tr["error"][m_t].mean()))
    out["p99_rel_err_median"] = float(np.median(p99_err))
    out["p99_rel_err_worst"] = float(np.max(p99_err))
    out["p50_rel_err_median"] = float(np.median(p50_err))
    out["error_rate_abs_err_pp_mean"] = float(100 * np.mean(rate_err))

    # where the budget went
    out["share_kept_export"] = float(np.mean(k["endpoint"] == EXPORT_ENDPOINT))
    out["share_kept_errors"] = float(np.mean(k["error"]))

    if scenario == "incident":
        inc_windows = [t for t in INCIDENT_WINDOWS if t < len(log.truth)]
        inc = np.isin(k["t"], inc_windows)
        out["incident_kept_orders_errors"] = int(
            np.sum(inc & (k["endpoint"] == INCIDENT_ENDPOINT) & k["error"]))
        maes = []
        for t in inc_windows:
            mk = (k["t"] == t) & (k["endpoint"] == INCIDENT_ENDPOINT)
            mt = (tr["t"] == t) & (tr["endpoint"] == INCIDENT_ENDPOINT)
            maes.append(hajek_mean(k["error"][mk], k["p"][mk]) - tr["error"][mt].mean())
        out["incident_orders_rate_mae_pp"] = float(100 * np.mean(np.abs(maes)))
        out["incident_orders_rate_bias_pp"] = float(100 * np.mean(maes))
        out["incident_budget_ratio_max"] = float(
            max(log.kept_per_window[t] for t in inc_windows) / budget)
        # how much of the non incident traffic stayed visible during the storm
        other = inc & (k["endpoint"] != INCIDENT_ENDPOINT)
        out["incident_kept_other_per_window"] = float(other.sum() / len(inc_windows))

    if scenario == "regression":
        reg = k["t"] >= REGRESSION_START
        reg_t = tr["t"] >= REGRESSION_START
        mk_c = reg & (k["stratum"] == REG_STRATUM)
        mk_s = reg & (k["stratum"] == REG_STABLE)
        out["regression_kept_canary_per_window"] = float(
            mk_c.sum() / (len(log.truth) - REGRESSION_START))
        est = (weighted_quantile(k["latency_ms"][mk_c], w_k[mk_c], 0.5)
               / weighted_quantile(k["latency_ms"][mk_s], w_k[mk_s], 0.5))
        true = (np.median(tr["latency_ms"][reg_t & (tr["stratum"] == REG_STRATUM)])
                / np.median(tr["latency_ms"][reg_t & (tr["stratum"] == REG_STABLE)]))
        out["regression_p50_ratio_est"] = float(est)
        out["regression_p50_ratio_true"] = float(true)
        # time to first window with >= 5 kept regressed traces after onset
        per_t = [int(np.sum((k["t"] == t) & (k["stratum"] == REG_STRATUM)))
                 for t in range(REGRESSION_START, len(log.truth))]
        out["regression_windows_with_5plus"] = float(np.mean(np.array(per_t) >= 5))
    return out
