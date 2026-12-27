"""Online per stratum latency baseline, learned from the sampled store.

The scoring model needs to know what "normal" looks like for every stratum
(endpoint x version) in order to call a trace surprising. In a realistic
deployment that model is refreshed from the trace backend, which only holds the
sample. The sample is deliberately enriched with surprising traces, so a model
fitted to it without correction learns that slow is normal and stops seeing
slowness. Fitting with the inverse inclusion weights removes that feedback
loop; ``weighted=False`` exists only to measure how much it matters.
"""

from __future__ import annotations

import numpy as np


class StratumBaseline:
    """Exponentially discounted weighted mean and variance of log latency."""

    def __init__(self, n_strata: int, decay: float = 0.8, weighted: bool = True,
                 min_weight: float = 5.0):
        self.n = n_strata
        self.decay = decay
        self.weighted = weighted
        self.min_weight = min_weight
        self.s0 = np.zeros(n_strata)
        self.s1 = np.zeros(n_strata)
        self.s2 = np.zeros(n_strata)
        self.n_obs = np.zeros(n_strata)

    def update(self, stratum: np.ndarray, log_latency: np.ndarray, p: np.ndarray,
               error: np.ndarray) -> None:
        """Fold one window of kept, successful traces into the statistics."""
        ok = ~error
        k = stratum[ok]
        x = log_latency[ok]
        w = (1.0 / p[ok]) if self.weighted else np.ones(ok.sum())
        self.s0 *= self.decay
        self.s1 *= self.decay
        self.s2 *= self.decay
        self.n_obs *= self.decay
        self.s0 += np.bincount(k, weights=w, minlength=self.n)
        self.s1 += np.bincount(k, weights=w * x, minlength=self.n)
        self.s2 += np.bincount(k, weights=w * x * x, minlength=self.n)
        self.n_obs += np.bincount(k, minlength=self.n)

    @property
    def ready(self) -> np.ndarray:
        return self.n_obs >= self.min_weight

    def mean_sd(self) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = self.s1 / self.s0
            var = self.s2 / self.s0 - mean**2
        sd = np.sqrt(np.clip(var, 1e-4, None))
        return mean, sd

    def zscore(self, stratum: np.ndarray, log_latency: np.ndarray) -> np.ndarray:
        """Standardised surprise; zero for strata the model has not learned yet."""
        mean, sd = self.mean_sd()
        z = (log_latency - mean[stratum]) / sd[stratum]
        return np.where(self.ready[stratum], np.nan_to_num(z), 0.0)
