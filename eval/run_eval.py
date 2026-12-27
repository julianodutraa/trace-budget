"""Reproduce every number in the README.

    python eval/run_eval.py            # 20 seeds per scenario, about 1 minute
    python eval/run_eval.py --seeds 3  # quick check

Writes eval/results.json (all per seed metrics plus summaries).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from tracebudget.generator import N_STRATA, SCENARIOS, generate_window  # noqa: E402
from tracebudget.policies import Surprise, TailRule, Uniform  # noqa: E402
from tracebudget.simulate import BUDGET_FRAC, REG_STRATUM, run, score  # noqa: E402

CALIBRATION_SEED = 999
CALIBRATION_SIZE = 200_000


def calibrated_rule() -> TailRule:
    cal = generate_window(np.random.default_rng(CALIBRATION_SEED), CALIBRATION_SIZE, "steady", 0)
    return TailRule.calibrate(cal, BUDGET_FRAC * CALIBRATION_SIZE)


def policies(rule: TailRule):
    return [
        Uniform(),
        TailRule(rule.threshold_ms, rule.fill),
        TailRule(rule.threshold_ms, rule.fill, capped=True),
        Surprise(canary_vs_stable=False),
        Surprise(weighted_baseline=False),
        Surprise(oracle=True),
        Surprise(),
    ]


def baseline_bias(policy: Surprise, log) -> float:
    """Mean absolute error (percent, geometric) of the learned stratum medians."""
    mean, _ = policy.baseline.mean_sd()
    errs = []
    for s in range(N_STRATA):
        xs = np.concatenate([np.log(w.latency_ms[(w.stratum == s) & ~w.error])
                             for w in log.truth[-10:]])
        errs.append(abs(np.exp(mean[s] - xs.mean()) - 1))
    return float(100 * np.mean(errs))


def summarize(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        out[k] = {"mean": round(float(v.mean()), 4), "ci95": round(float(1.96 * se), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).with_name("results.json")))
    args = ap.parse_args()

    t0 = time.time()
    rule = calibrated_rule()
    results: dict = {
        "config": {"budget_frac": BUDGET_FRAC, "seeds": args.seeds,
                   "tail_rule_threshold_ms": round(rule.threshold_ms, 1),
                   "tail_rule_fill": round(rule.fill, 6)},
        "per_seed": {}, "summary": {}, "timeline_regression_seed1": {},
    }
    for scenario in SCENARIOS:
        results["per_seed"][scenario] = {}
        results["summary"][scenario] = {}
        for idx in range(len(policies(rule))):
            rows = []
            name = None
            for seed in range(1, args.seeds + 1):
                pol = policies(rule)[idx]
                name = pol.name
                log = run(pol, scenario, seed)
                r = score(log, scenario)
                if isinstance(pol, Surprise) and scenario == "steady":
                    r["baseline_median_err_pct"] = baseline_bias(pol, log)
                rows.append({k: round(v, 5) for k, v in r.items()})
                if scenario == "regression" and seed == 1:
                    results["timeline_regression_seed1"][name] = [
                        int(np.sum(d["stratum"] == REG_STRATUM)) for d in log.kept]
            results["per_seed"][scenario][name] = rows
            results["summary"][scenario][name] = summarize(rows)
            print(f"{scenario:10s} {name:30s} done", flush=True)
    results["runtime_s"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.out} in {results['runtime_s']} s")


if __name__ == "__main__":
    main()
