"""Cost arithmetic.

The dollars-per-token figure is computed, never quoted. The formula, pinned in
FACTS.md section 3::

    $/1M tokens = (GPU $/hr / 3600) / (tok/s) * 1e6

The harness fills ``tok/s`` from a real run and takes the GPU hourly rate from a config
value the student sets to their cloud's actual price. There is no default dollar figure;
if the rate is not set, the cost cell stays empty and the report says so.
"""

from __future__ import annotations


def dollars_per_million_tokens(
    gpu_dollars_per_hour: float,
    tokens_per_second: float,
) -> float:
    """Return the cost in dollars to generate one million output tokens.

    Parameters
    ----------
    gpu_dollars_per_hour:
        The host's hourly rate, supplied by the student from their cloud bill.
    tokens_per_second:
        Measured output throughput from the benchmark.

    Returns
    -------
    float
        Dollars per one million tokens.

    Raises
    ------
    ValueError
        If either input is not positive. A zero or negative throughput has no meaningful
        cost, and we refuse to invent one.
    """

    if gpu_dollars_per_hour <= 0:
        raise ValueError("gpu_dollars_per_hour must be positive")
    if tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be positive")
    dollars_per_second = gpu_dollars_per_hour / 3600.0
    dollars_per_token = dollars_per_second / tokens_per_second
    return dollars_per_token * 1_000_000.0


def cost_ratio(baseline_cost: float, quant_cost: float) -> float:
    """Return how many times cheaper the quant is (baseline / quant).

    A value above 1 means the quant costs less per token.
    """

    if quant_cost <= 0:
        raise ValueError("quant_cost must be positive")
    return baseline_cost / quant_cost
