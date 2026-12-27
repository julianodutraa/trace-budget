# The regression that became normal in one window

Every tracing pipeline I have seen makes the same bet. Storing every trace is too expensive, so the collector keeps a small fraction, and the fraction is chosen by a rule that sounds obviously right: keep every error, keep everything slow, sample the rest at random. The bet is that the traces you will need later are the ones the rule keeps.

I wanted to know how good that bet is, and whether a learned sampler could do better without costing more. So I built a small benchmark and a sampler, and measured both against the questions an on call engineer actually asks. The most useful thing I learned came from a bug in my own sampler, and it has nothing to do with the rule.

## Three ways a sensible rule fails

The benchmark is a synthetic fleet of eight endpoints with two deployment versions each, a stable build and a canary that receives 5% of traffic. Latency is lognormal with a heavy tail, error rates are a fraction of a percent, and traffic arrives in windows of 20,000 completed traces. The budget is 1% of traffic, 200 traces per window. Three scenarios: steady traffic, an error storm in which 30% of one service's requests fail for sixteen windows, and a canary release that makes a 35 ms endpoint four times slower.

The rule was calibrated the way a careful engineer would: the latency threshold was chosen so that rule hits use half the steady state budget, and the random fill uses the rest. The threshold landed at 4.7 seconds.

That number is the first failure. One endpoint in the fleet is a batch export with a median of 2.4 seconds. It is slow by design and almost never interesting, and it is the only endpoint whose tail crosses 4.7 seconds. It took 32% of all stored traces while carrying 4% of traffic. A global threshold is calibrated to the slowest thing you run.

The second failure is the incident. During the storm, "keep every error" means keeping 30% of a service's traffic. The rule stored 5.4 times its budget in the worst window. Collector operators know this and add a rate limiter, which brings spend back to budget by scaling everything down. Then the storm eats the budget: healthy services went from 172 visible traces per window to 35, at the exact moment someone is trying to rule them out.

The third failure is quieter. The canary regression took an endpoint from 35 ms to about 140 ms. Nothing about it is slow in absolute terms, so the rule never looks at it, and it kept 1.5 traces of the regressed build per window. In 98% of windows an engineer opening the trace store would have found fewer than five examples of the release they were trying to debug.

## Sampling as a design, not a filter

The sampler I built starts from survey statistics rather than from filtering. If every trace is stored with a known probability `p`, and `p` is never zero, then weighting each stored trace by `1/p` gives unbiased estimates of any population total. This is the Horvitz Thompson estimator, and it is seventy years old. Error rates become ratios of two weighted totals, and percentiles come from the weighted empirical distribution. The consequence is liberating: you can store traces with wildly unequal probabilities and still compute honest dashboards from the store, as long as `p` is written next to each trace.

Once that is in place, the sampling decision becomes an allocation problem. Each trace gets a score, `1 + alpha * error + beta * max(0, z - z0)`, where `z` is how surprising its latency is relative to a baseline for its own endpoint and version. Each stratum gets a floor so that small strata are never starved, and a scalar is found by bisection so that the sum of `clip(c * score, floor, 1)` equals the budget exactly. The spend is a constraint, solved per window, not an outcome of whatever traffic arrives.

The surprise score uses an online model of what normal latency looks like per stratum. In a real deployment that model is refreshed from the trace backend, which means it learns from the sample. Here is the first trap. The sample is enriched with slow traces on purpose, so a model fitted to it naively learns that slow is normal. With `1/p` weights, the learned stratum medians were off by 5.3%. Without them, 17.5%. The unweighted model saw fewer surprises and kept 25% fewer traces of the regressed canary. The weights that make the dashboards unbiased also make the model unbiased, for the same reason.

## The bug that taught me the most

My first version scored every trace against the baseline of its own stratum, and the summary metrics looked good. Then I plotted the number of regressed canary traces kept per window, and the shape was strange: 32 traces in the first window after the regression, then back to about four per window for the rest of the run.

The model was doing exactly what it was built to do. An online baseline with discounting adapts to the distribution it sees, and from its point of view the canary stratum had simply shifted. Within one decision window, a fourfold regression had become the new normal. The sampler that was supposed to notice the release had learned to ignore it.

The fix is a modelling decision, not a tuning one: score canary traces against the baseline of the stable build of the same endpoint. That turns the regression into a permanent surprise for as long as it exists. Over twenty seeds, kept traces of the regressed build went from 4.4 per window to 23.2, and the share of windows with at least five examples went from 36% to 100%. An oracle that sees every trace scored 23.3, so the anchored model is essentially at the ceiling.

I find this the most transferable lesson of the project. Any adaptive anomaly model that is allowed to learn from the thing it is supposed to judge will eventually judge it normal. Canary analysis tools compare canary against baseline for exactly this reason; the same discipline belongs inside a sampler.

## What the numbers say, including where it loses

At the same budget, the sampler cut the median error of per endpoint p99 latency from 11.2% (uniform) and 13.1% (rule) to 3.3%. The worst stratum went from errors above 150% to 28%. It gave the batch export endpoint 5% of the store instead of 32%. During the storm its spend stayed at budget and healthy services kept 117 visible traces per window.

It also loses in two places, and both are instructive.

During the storm, its per window estimate of the failing service's error rate was off by 8.3 percentage points, against 6.8 for plain random sampling. It spends budget on errors, so it keeps fewer successes of that service, and the ratio gets noisier. The rate limited rule was far worse, 18.3 points off with a bias of more than 10 points, because successes of the failing service were kept with probability near 0.001 and the ratio estimator's small sample bias took over. Unbiased totals do not make an unbiased dashboard when the effective sample is two traces. The honest conclusion is that the error rate of a burning service belongs to counters, not traces.

The second loss is to my own expectations. Every policy, including uniform random sampling, estimated the canary's latency ratio correctly, between 3.97 and 4.08 against a truth of 4.01. A large, frequent effect does not need a clever sampler to be measured. What the sampler buys is evidence: concrete slow traces of the regressed build that someone can open, read and fix.

## What I would take to production

Record `p` on every stored trace, and treat any query over the store that ignores it as a bug. Put the budget in the solver, not in a rate limiter downstream. Give every stratum a floor. Fit any model that learns from the store with the same weights the dashboards use. And never let an adaptive baseline judge a canary against itself.

The benchmark is synthetic and simple: root level attributes only, independent traces, eight endpoints. The directions of the effects are the claim, not the exact numbers. The code, tests and the full evaluation, which regenerates every figure in about ninety seconds, are at [github.com/julianodutraa/trace-budget](https://github.com/julianodutraa/trace-budget).
