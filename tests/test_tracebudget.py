import numpy as np
import pytest

from tracebudget.baseline import StratumBaseline
from tracebudget.estimators import hajek_mean, ht_total, weighted_quantile
from tracebudget.generator import (
    INCIDENT_ENDPOINT,
    INCIDENT_ERROR_RATE,
    REGRESSION_ENDPOINT,
    generate_window,
)
from tracebudget.policies import Surprise, TailRule, Uniform, solve_budget
from tracebudget.simulate import REG_STRATUM, run, score


def test_solve_budget_hits_budget_and_bounds():
    rng = np.random.default_rng(0)
    s = 1 + rng.exponential(5, 10_000)
    floor = np.full(10_000, 1e-4)
    p = solve_budget(s, floor, 150.0)
    assert p.sum() == pytest.approx(150.0, rel=1e-6)
    assert np.all(p >= 1e-4 - 1e-15) and np.all(p <= 1.0)
    # monotone in score
    order = np.argsort(s)
    assert np.all(np.diff(p[order]) >= -1e-12)


def test_solve_budget_scales_floors_when_they_exceed_budget():
    p = solve_budget(np.ones(100), np.full(100, 0.5), 10.0)
    assert p.sum() == pytest.approx(10.0)
    assert np.all(p > 0)


def test_ht_total_is_unbiased_under_unequal_probabilities():
    rng = np.random.default_rng(1)
    y = rng.exponential(1.0, 2_000)
    p = np.clip(0.002 + 0.05 * y / y.max(), 0, 1)
    ests = []
    for _ in range(3_000):
        keep = rng.random(y.size) < p
        ests.append(ht_total(y[keep], p[keep]))
    assert np.mean(ests) == pytest.approx(y.sum(), rel=0.02)


def test_ht_total_rejects_zero_probability():
    with pytest.raises(ValueError):
        ht_total(np.array([1.0]), np.array([0.0]))


def test_hajek_with_equal_probabilities_is_plain_mean():
    x = np.array([0, 1, 1, 0, 1.0])
    assert hajek_mean(x, np.full(5, 0.3)) == pytest.approx(0.6)


def test_weighted_quantile_matches_duplication():
    v = np.array([1.0, 2.0, 3.0])
    w = np.array([1.0, 1.0, 8.0])
    dup = np.array([1.0, 2.0] + [3.0] * 8)
    for q in (0.05, 0.15, 0.5, 0.99):
        assert weighted_quantile(v, w, q) == weighted_quantile(dup, np.ones(dup.size), q)


def test_generator_incident_and_regression_effects():
    rng = np.random.default_rng(2)
    w = generate_window(rng, 200_000, "incident", 20)
    m = w.endpoint == INCIDENT_ENDPOINT
    assert w.error[m].mean() == pytest.approx(INCIDENT_ERROR_RATE, abs=0.01)
    r = generate_window(np.random.default_rng(3), 200_000, "regression", 30)
    m = r.endpoint == REGRESSION_ENDPOINT
    ratio = np.median(r.latency_ms[m & r.canary]) / np.median(r.latency_ms[m & ~r.canary])
    assert ratio == pytest.approx(4.0, rel=0.1)
    with pytest.raises(ValueError):
        generate_window(rng, 10, "nope", 0)


def test_tail_rule_calibration_uses_budget_in_expectation():
    cal = generate_window(np.random.default_rng(4), 100_000, "steady", 0)
    rule = TailRule.calibrate(cal, 1_000.0)
    assert rule.probabilities(cal, 1_000.0).sum() == pytest.approx(1_000.0, rel=0.01)


def test_tail_rule_blows_budget_during_incident_unless_capped():
    cal = generate_window(np.random.default_rng(4), 100_000, "steady", 0)
    rule = TailRule.calibrate(cal, 1_000.0)
    storm = generate_window(np.random.default_rng(5), 20_000, "incident", 20)
    assert rule.probabilities(storm, 200.0).sum() > 3 * 200.0
    capped = TailRule(rule.threshold_ms, rule.fill, capped=True)
    assert capped.probabilities(storm, 200.0).sum() == pytest.approx(200.0)


def test_surprise_keeps_exact_expected_budget_with_positive_probabilities():
    pol = Surprise()
    rng = np.random.default_rng(6)
    for t in range(4):
        w = generate_window(rng, 20_000, "incident", 16 + t)
        p = pol.probabilities(w, 200.0)
        assert p.sum() == pytest.approx(200.0, rel=1e-6)
        assert p.min() > 0
        kept = rng.random(len(w)) < p
        pol.observe(w, kept, p)


def test_unweighted_baseline_learns_slow_as_normal():
    """Fitting the baseline to the enriched sample without 1/p inflates it."""
    rng = np.random.default_rng(7)
    w = generate_window(rng, 50_000, "steady", 0)
    x = np.log(w.latency_ms)
    s = 0  # GET /health stable, the largest stratum
    in_s = w.stratum == s
    slow = in_s & (x > np.quantile(x[in_s], 0.9))
    p = np.clip(0.002 * (1 + 30 * slow), 0, 1)
    kept = rng.random(len(w)) < p
    a = StratumBaseline(16, weighted=True)
    b = StratumBaseline(16, weighted=False)
    for m in (a, b):
        m.update(w.stratum[kept], x[kept], p[kept], w.error[kept])
    truth = x[(w.stratum == s) & ~w.error].mean()
    assert abs(a.mean_sd()[0][s] - truth) < 0.1
    assert b.mean_sd()[0][s] - truth > 0.2


def test_canary_anchor_keeps_regressed_traces_after_onset():
    anchored = run(Surprise(), "regression", seed=11, n_windows=20)
    self_ref = run(Surprise(canary_vs_stable=False), "regression", seed=11, n_windows=20)
    a = [int(np.sum(d["stratum"] == REG_STRATUM)) for d in anchored.kept][10:]
    b = [int(np.sum(d["stratum"] == REG_STRATUM)) for d in self_ref.kept][10:]
    assert np.mean(a) > 3 * np.mean(b)


def test_score_reports_budget_and_accuracy_metrics():
    log = run(Uniform(), "incident", seed=3, n_windows=32)
    r = score(log, "incident")
    for key in ("budget_ratio_mean", "p99_rel_err_median", "incident_orders_rate_mae_pp",
                "incident_budget_ratio_max"):
        assert key in r
    assert r["budget_ratio_mean"] == pytest.approx(1.0, abs=0.05)


def test_surprise_beats_uniform_on_p99_accuracy():
    u = score(run(Uniform(), "steady", seed=5, n_windows=24), "steady")
    s = score(run(Surprise(), "steady", seed=5, n_windows=24), "steady")
    assert s["p99_rel_err_median"] < u["p99_rel_err_median"]
