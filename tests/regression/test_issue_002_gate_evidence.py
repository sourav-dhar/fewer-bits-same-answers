"""Issue #2: the gate returned SHIP with missing, partial or non-finite evidence."""

from __future__ import annotations

import math

import pytest

from qgate.gate import BLOCK, TaskDelta, evaluate_gate
from qgate.report import MEASURED, NOT_MEASURED, cell


def _full(registry, **override):
    return [TaskDelta(t.id, 80.0, override.get(t.id, 80.0)) for t in registry.suite.tasks]


def _gate(registry, deltas, throughput=1.9, vram=2.0):
    return evaluate_gate(deltas, throughput, vram, registry.suite, registry.gate)


def test_no_scores_at_all_blocks(registry):
    result = _gate(registry, [])
    assert result.verdict == BLOCK
    assert not result.accuracy_pass
    assert result.average_drop is None


def test_missing_reasoning_tasks_block_and_are_named(registry):
    result = _gate(registry, [TaskDelta("winogrande", 80.0, 80.0)])
    assert result.verdict == BLOCK
    assert any("gsm8k" in f and "not evaluated" in f for f in result.failures)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_quant_score_blocks(registry, bad):
    result = _gate(registry, _full(registry, gsm8k=bad))
    assert result.verdict == BLOCK
    assert any("gsm8k" in f and "finite" in f for f in result.failures)


def test_non_finite_baseline_score_blocks(registry):
    deltas = _full(registry)
    deltas[0] = TaskDelta(deltas[0].task_id, math.nan, 80.0)
    assert _gate(registry, deltas).verdict == BLOCK


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -1.0])
@pytest.mark.parametrize("which", ["throughput", "vram"])
def test_unusable_efficiency_ratio_blocks(registry, which, bad):
    result = _gate(registry, _full(registry), **{which: bad})
    assert result.verdict == BLOCK
    assert not getattr(result, f"{which}_pass")


def test_scorecard_never_serialises_nan(registry):
    cell_value = cell(math.nan, MEASURED)
    assert cell_value == {"value": None, "kind": NOT_MEASURED}
