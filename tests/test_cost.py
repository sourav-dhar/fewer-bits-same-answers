"""The dollars-per-token arithmetic against hand-worked values.

The formula (FACTS.md section 3) is:

    $/1M tokens = (GPU $/hr / 3600) / (tok/s) * 1e6

At $3.60/hr and 1000 tok/s: 3.60/3600 = 0.001 $/s, / 1000 = 1e-6 $/tok, * 1e6 = $1.00
per million tokens. That round number makes the test easy to verify by hand.
"""

from __future__ import annotations

import math

import pytest

from qgate.cost import cost_ratio, dollars_per_million_tokens


def test_round_number_hand_worked():
    # $3.60/hr, 1000 tok/s -> exactly $1.00 per 1M tokens.
    assert math.isclose(
        dollars_per_million_tokens(3.60, 1000.0), 1.00, rel_tol=1e-9
    )


def test_doubling_throughput_halves_cost():
    base = dollars_per_million_tokens(2.50, 1000.0)
    faster = dollars_per_million_tokens(2.50, 2000.0)
    assert math.isclose(faster, base / 2.0, rel_tol=1e-9)


def test_second_worked_value():
    # $2.00/hr, 500 tok/s: 2/3600 = 5.5556e-4 $/s, /500 = 1.1111e-6 $/tok, *1e6 = $1.1111
    got = dollars_per_million_tokens(2.00, 500.0)
    assert math.isclose(got, 2.0 / 3600.0 / 500.0 * 1e6, rel_tol=1e-12)
    assert math.isclose(got, 1.1111111111, rel_tol=1e-6)


def test_non_positive_inputs_raise():
    with pytest.raises(ValueError):
        dollars_per_million_tokens(0.0, 1000.0)
    with pytest.raises(ValueError):
        dollars_per_million_tokens(2.50, 0.0)
    with pytest.raises(ValueError):
        dollars_per_million_tokens(-1.0, 1000.0)


def test_cost_ratio():
    # A quant that costs half as much per token has a ratio of 2.0.
    assert math.isclose(cost_ratio(1.00, 0.50), 2.0, rel_tol=1e-9)
    with pytest.raises(ValueError):
        cost_ratio(1.00, 0.0)
