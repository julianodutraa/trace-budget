"""Synthetic trace stream for a small service fleet.

Each trace is reduced to the four attributes a tail sampler can see once the
trace is complete: endpoint, deployment version (stable or canary), end to end
latency in milliseconds and an error flag. Traffic arrives in fixed size
windows (think one window per collector decision interval).

Three scenarios are provided:

* ``steady``      normal traffic, nothing broken.
* ``incident``    an error storm: 30% of ``POST /orders`` requests fail for 16
                  windows in the middle of the run.
* ``regression``  the canary of ``GET /items`` becomes 4x slower from window 8
                  onward. 4x of 35 ms is still far below any global latency
                  threshold, so this is the failure a global rule cannot see.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# name, traffic share, median latency (ms), log sigma, base error rate
ENDPOINTS: list[tuple[str, float, float, float, float]] = [
    ("GET /health", 0.30, 4.0, 0.30, 0.0005),
    ("GET /items", 0.22, 35.0, 0.45, 0.002),
    ("POST /orders", 0.14, 120.0, 0.50, 0.003),
    ("GET /search", 0.12, 180.0, 0.60, 0.002),
    ("POST /ingest", 0.10, 260.0, 0.50, 0.004),
    ("GET /reports", 0.07, 650.0, 0.55, 0.003),
    ("POST /export", 0.04, 2400.0, 0.45, 0.005),
    ("POST /refund", 0.01, 90.0, 0.50, 0.004),
]
N_ENDPOINTS = len(ENDPOINTS)
CANARY_SHARE = 0.05
N_STRATA = 2 * N_ENDPOINTS  # endpoint x {stable, canary}

INCIDENT_ENDPOINT = 2  # POST /orders
INCIDENT_WINDOWS = range(16, 32)
INCIDENT_ERROR_RATE = 0.30

REGRESSION_ENDPOINT = 1  # GET /items
REGRESSION_START = 8
REGRESSION_FACTOR = 4.0

SCENARIOS = ("steady", "incident", "regression")


@dataclass
class Window:
    endpoint: np.ndarray  # int, shape (n,)
    canary: np.ndarray  # bool
    latency_ms: np.ndarray  # float
    error: np.ndarray  # bool

    @property
    def stratum(self) -> np.ndarray:
        return self.endpoint * 2 + self.canary.astype(int)

    def __len__(self) -> int:
        return len(self.endpoint)


def stratum_name(k: int) -> str:
    name = ENDPOINTS[k // 2][0]
    return f"{name} [{'canary' if k % 2 else 'stable'}]"


def generate_window(
    rng: np.random.Generator, n: int, scenario: str, t: int
) -> Window:
    """Draw one window of ``n`` completed traces for ``scenario`` at index ``t``."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    shares = np.array([e[1] for e in ENDPOINTS])
    shares = shares / shares.sum()
    endpoint = rng.choice(N_ENDPOINTS, size=n, p=shares)
    canary = rng.random(n) < CANARY_SHARE

    median = np.array([e[2] for e in ENDPOINTS])[endpoint]
    sigma = np.array([e[3] for e in ENDPOINTS])[endpoint]
    log_lat = np.log(median) + sigma * rng.standard_normal(n)
    # heavy tail: 1% of requests hit a slow path (GC pause, cold cache, retry)
    slow = rng.random(n) < 0.01
    log_lat = log_lat + slow * np.abs(rng.standard_normal(n)) * 1.2

    err_rate = np.array([e[4] for e in ENDPOINTS])[endpoint]
    if scenario == "incident" and t in INCIDENT_WINDOWS:
        err_rate = np.where(endpoint == INCIDENT_ENDPOINT, INCIDENT_ERROR_RATE, err_rate)
    error = rng.random(n) < err_rate
    # failed requests tend to be a bit slower (timeouts before the error)
    log_lat = log_lat + error * 0.3

    if scenario == "regression" and t >= REGRESSION_START:
        hit = (endpoint == REGRESSION_ENDPOINT) & canary
        log_lat = log_lat + hit * np.log(REGRESSION_FACTOR)

    return Window(endpoint=endpoint, canary=canary, latency_ms=np.exp(log_lat), error=error)
