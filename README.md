# trace-budget

Budgeted tail sampling for distributed traces that keeps the dashboards honest. An online anomaly model decides which traces are worth storing, a per window solver holds the storage budget exactly, and every kept trace carries its inclusion probability so latency percentiles and error rates computed from the sample stay unbiased.

## Executive summary

Tracing is one of the most expensive lines in an observability bill, so almost every organisation stores only a small fraction of its traces. The fraction is usually chosen by a static rule in the collector: keep every error, keep everything slower than some global threshold, sample the rest at random. That rule has three business failures that do not show up until the day they matter.

First, it breaks the budget exactly when an incident starts. In the benchmark here, a rule tuned to use 1% of traffic in steady state stored 5.4 times its budget during an error storm. If a rate limiter is added to protect the budget, the storm crowds out almost everything else: visibility into the healthy services fell from 172 traces per window to 35, and the error rate dashboard for the failing service was off by 18 percentage points on average.

Second, a global latency threshold spends the budget on endpoints that are slow by design. A third of the stored traces came from one batch export endpoint that is always slow and almost never interesting.

Third, it cannot see a regression that is slow only relative to its own endpoint. A canary build that made a 35 ms endpoint four times slower stayed far below the global threshold, and the rule kept 1.5 of its traces per window. An engineer debugging the release would have had a usable set of examples (five or more) in 2% of the windows.

The sampler in this repository replaces the rule with a scored, budgeted decision. It keeps the same storage cost (the expected number of stored traces equals the budget in every window, incidents included), cuts the median error of per endpoint p99 latency from 11% to 3%, and keeps 23 traces per window of the regressed canary, with five or more in every window. It is not better everywhere: during the error storm its per window error rate estimate for the failing service is noisier than plain random sampling (8.3 against 6.8 percentage points). The numbers, the losses and the reasons are below.

The value proposition for a platform owner is simple: the same trace bill, dashboards that can be trusted, and evidence for the failures that actually page people.

## Results at a glance

All policies run at the same budget, 1% of traffic, over 48 windows of 20,000 traces, 20 seeds per scenario. Values are means over seeds with 95% intervals in `eval/results.json`.

| Policy | p99 error, median stratum (steady) | Budget used, worst window (incident) | Healthy traffic kept per window (incident) | Regressed canary traces kept per window |
|---|---|---|---|---|
| Uniform random | 11.2% | 1.13x | 172 | 2.2 |
| Tail rule (errors, global threshold, random fill) | 13.1% | 5.45x | 181 | 1.5 |
| Tail rule with rate limit | 12.9% | 1.12x | 35 | 1.5 |
| Surprise, self referenced baseline | 3.3% | 1.11x | 117 | 4.4 |
| Surprise, baseline fitted without weights | 4.4% | 1.11x | 94 | 17.4 |
| **Surprise (this repo)** | **3.3%** | **1.11x** | **117** | **23.2** |
| Surprise with an oracle baseline (upper bound) | 3.4% | 1.11x | 117 | 23.3 |

The "worst window" budget ratio is above 1.0 for every policy because the sampler draws independent Bernoulli decisions; the expected count equals the budget exactly and the observed count fluctuates around it. Only the plain tail rule is structurally over budget.

## How it works

1. **Collect.** The collector buffers each trace until it completes, then sees endpoint, deployment version, end to end latency and error status.
2. **Score.** An online baseline per stratum (endpoint times version) gives each trace a latency surprise `z`. The score is `1 + alpha * error + beta * max(0, z - z0)`.
3. **Floor.** Every stratum is guaranteed a minimum expected number of kept traces per window, and every trace a strictly positive probability.
4. **Solve.** A scalar `c` is found by bisection so that `sum(clip(c * score, floor, 1))` equals the budget exactly.
5. **Sample and record.** Each trace is kept with its probability `p`, and `p` is written next to it in the store.
6. **Estimate.** Dashboards weight each kept trace by `1/p`: Horvitz Thompson totals, Hajek ratios, weighted quantiles.
7. **Learn.** The baseline is refreshed from the store with the same `1/p` weights, and canary traces are scored against the baseline of the stable build of their endpoint.

## Method

**Why probabilities, not decisions.** For any design in which trace `i` is stored with known probability `p_i > 0`, the Horvitz Thompson estimator of a population total

    T_hat = sum over kept i of y_i / p_i

is unbiased, `E[T_hat] = sum over all i of y_i`, regardless of how unequal the `p_i` are. Error rates are ratios of two totals and use the Hajek form `sum(w_i * err_i) / sum(w_i)` with `w_i = 1/p_i`, which is consistent and has lower variance than the pure HT ratio, at the cost of a small sample ratio bias that matters (see findings). Quantiles invert the weighted empirical CDF. The only requirements are that `p_i` is recorded and never zero, which is why the floor exists.

**Budget as a constraint, not a hope.** The map `c -> sum(clip(c * s_i, f_i, 1))` is continuous and non decreasing, so bisection finds the `c` that spends exactly `B` expected traces in each window. When the floors alone exceed `B`, they are scaled proportionally, which keeps every probability positive. A rule based sampler has no such constraint: its spend is a function of the traffic it sees, and incidents change the traffic.

**What the score optimises.** Under Poisson sampling, the variance of an HT total is `sum (1 - p_i) / p_i * y_i^2`, minimised under a budget by `p_i` proportional to `|y_i|`. No single `y` exists for a trace store that has to answer many questions, so the score is a proxy for the variables that matter most to on call work: errors, and latency in the tail of the trace's own distribution. The floor is the part that protects every other question.

**The baseline is learned from the sample.** In a realistic deployment the scoring model is refreshed from the trace backend, which only holds the sample. That sample is enriched with surprising traces by construction. A model fitted to it without weights learns that slow is normal: its stratum medians were off by 17.5% against 5.3% with `1/p` weights (0.65% for an oracle that sees every trace), it scored fewer traces as surprising, and it kept 25% fewer regressed canary traces.

**Canary against stable.** An online baseline with discounting (decay 0.8 per window) adapts to whatever it sees. A regression shipped with a canary is, from the model's point of view, a change of distribution in the canary stratum, and the model absorbs it. Scoring canary traces against the stable build of the same endpoint turns the regression into a permanent surprise for as long as it exists.

## Findings, including the ones that do not flatter the method

**The regression became normal in one window.** With each stratum scored against its own baseline, the regressed canary produced a spike of 32 kept traces in the first window after onset, then fell back to about 4 per window for the rest of the run. Averaged over 20 seeds the self referenced model kept 4.4 per window and had five or more in 36% of windows. Anchoring the canary to the stable baseline kept 23.2 per window and five or more in all windows. This was found by measuring the per window timeline, not by design, and it is the single most important decision in the policy.

**Every policy estimated the regression itself correctly.** The canary to stable p50 ratio was 4.01 in truth and between 3.97 and 4.08 for every policy, including uniform, with similar intervals. Design based estimation does not need a clever sampler to get a large, frequent effect right. What the sampler buys is debugging material: concrete slow traces of the regressed build to open and read.

**The rate limited rule is unbiased in theory and wrong in practice.** Scaling all probabilities in an over budget window keeps HT totals unbiased, but during the storm the non error traces of the failing service were kept with probability around 0.001, about two per window. The Hajek ratio then carries a large small sample bias: the error rate of the failing service was overestimated by 10.5 percentage points on average (interval 2.3) and off by 18.3 points per window. Unbiasedness of the total is not a property of the dashboard.

**The surprise policy loses on the incident service's error rate.** It concentrates budget on errors and keeps fewer non errors of the failing service than uniform, so its per window error rate estimate there was off by 8.3 points against 6.8 for uniform, with a bias of 2.2 points. The unweighted variant, which keeps more errors and a slightly different mix, scored 6.8. If the per window error rate of the failing service is the number that matters most during an incident, it should come from metrics (counters), not traces. That is the honest division of labour this benchmark supports.

**Global thresholds are calibrated to the slowest endpoint.** Calibrated so rule hits use half the steady budget, the threshold landed at 4.7 seconds, which only the batch export endpoint ever crosses. That endpoint then took 32% of the stored traces. The surprise policy gave it 5%, close to its 4% traffic share.

**Small strata destroy rule based error rate estimates.** The tail rule's mean absolute error rate error across strata was 0.68 percentage points with an interval of 0.83, driven by a few seeds in which a rare stratum kept its errors with probability 1 and almost none of its successes. The surprise policy, with per stratum floors, had 0.12 points.

## Reproduce

Python 3.10 or newer.

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pytest -q
    python eval/run_eval.py

`python -m pytest -q` runs 14 tests in under a second, including an unbiasedness check of the HT estimator under unequal probabilities, the budget solver, the feedback loop bias of an unweighted baseline, the budget blow up of the tail rule during an incident and the canary anchoring effect. `python eval/run_eval.py` regenerates `eval/results.json` in about 90 seconds; `--seeds 3` gives a quick run.

## Repository layout

    tracebudget/generator.py    synthetic trace stream and the three scenarios
    tracebudget/policies.py     uniform, tail rule, capped tail rule, surprise sampler, budget solver
    tracebudget/baseline.py     online weighted per stratum latency baseline
    tracebudget/estimators.py   Horvitz Thompson, Hajek and weighted quantile estimators
    tracebudget/simulate.py     runner and the metrics an on call engineer would check
    eval/run_eval.py            full benchmark, writes eval/results.json
    tests/                      pytest suite
    ARTICLE.md                  the long form write up

## Limitations

The traffic is synthetic: eight endpoints, two versions, lognormal latency with a heavy tail, independent traces. Real traces have spans, fan out and correlated failures across services, and the score here sees only root level attributes. The scenarios were designed to exercise known failure modes of static rules, so the size of the rule's failures depends on that design; the direction of each effect is the claim, not the exact number. Hyperparameters (`alpha = 30`, `beta = 15`, `z0 = 1`, three traces per stratum floor, decay 0.8) were set once and not tuned per scenario. A production version also needs head sampling compatibility, consistent decisions across collectors for the same trace, and storage of `p` in the span attributes.

## License

MIT, see `LICENSE`.
