"""Paired comparison of two models on the same questions.

A single accuracy figure on a few hundred questions carries a standard error of a couple of
points, which is wider than the gate's one-point line. Because baseline and candidate
answer the same questions, the difference can be measured far more precisely than either
score, and the share of questions whose answer changed can be reported directly.

This is evidence printed next to the gate's decision. It does not change the ship rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# One question's outcome: (score between 0 and 1, the answer the model gave).
Outcomes = dict[str, tuple[float, str]]


@dataclass(frozen=True)
class Paired:
    """What changed between baseline and candidate on one task."""

    n: int  # questions both models answered
    flip_rate: float  # percent of questions whose answer changed
    drop: float  # baseline minus candidate, in points
    ci_low: float  # 95% bootstrap interval for the drop
    ci_high: float
    worse: int  # right before, wrong after
    better: int  # wrong before, right after

    def as_dict(self) -> dict:
        return asdict(self)


def compare(
    baseline: Outcomes, quant: Outcomes, resamples: int = 10_000, seed: int = 0
) -> Paired | None:
    """Compare two sets of outcomes, or return ``None`` if they share no question."""

    keys = sorted(baseline.keys() & quant.keys())
    if not keys:
        return None
    diff = np.array([baseline[k][0] - quant[k][0] for k in keys], dtype=float) * 100.0
    flips = sum(baseline[k][1] != quant[k][1] for k in keys)

    # Resampling n per-question differences with replacement is a multinomial draw over
    # the distinct values, which is fast even for thousands of questions.
    values, counts = np.unique(diff, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(diff), counts / len(diff), resamples)
    means = (draws * values).sum(axis=1) / len(diff)
    low, high = np.percentile(means, [2.5, 97.5])

    return Paired(
        n=len(keys),
        flip_rate=round(100.0 * flips / len(keys), 4),
        drop=round(float(diff.mean()), 4),
        ci_low=round(float(low), 4),
        ci_high=round(float(high), 4),
        # "Right" is a score above one half, so that a fractional score (TruthfulQA's
        # probability mass) only counts when it actually changes sides.
        worse=sum(baseline[k][0] > 0.5 >= quant[k][0] for k in keys),
        better=sum(quant[k][0] > 0.5 >= baseline[k][0] for k in keys),
    )
