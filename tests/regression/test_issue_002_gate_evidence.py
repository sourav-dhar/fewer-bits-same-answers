"""Issue #2: the gate returned SHIP with missing, partial or non-finite evidence."""

from __future__ import annotations

import json
import math
import shutil

import pytest

from qgate.gate import BLOCK, TaskDelta, evaluate_gate
from qgate.registry import ConfigError, load_registry
from qgate.report import (
    MEASURED,
    NOT_MEASURED,
    CandidateInputs,
    build_scorecard,
    cell,
)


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


@pytest.mark.parametrize("baseline,quant", [(0.0, 0.0), (-5.0, -5.0), (80.0, 1e9), (101.0, 80.0)])
def test_impossible_scores_block(registry, baseline, quant):
    deltas = [TaskDelta(t.id, baseline, quant) for t in registry.suite.tasks]
    assert _gate(registry, deltas).verdict == BLOCK


def test_repeated_task_ids_cannot_dilute_the_average(registry):
    deltas = _full(registry) + [TaskDelta("winogrande", 80.0, 80.0)]
    result = _gate(registry, deltas)
    assert result.verdict == BLOCK
    assert any("winogrande" in f and "more than once" in f for f in result.failures)


@pytest.mark.parametrize("value", [".nan", ".inf", "-1.0"])
def test_unusable_threshold_is_a_config_error(tmp_path, repo_root, value):
    shutil.copytree(repo_root / "configs", tmp_path / "configs")
    gate = tmp_path / "configs" / "gate.yaml"
    text = gate.read_text()
    gate.write_text(text.replace("min_vram_ratio: 1.3", f"min_vram_ratio: {value}"))
    with pytest.raises(ConfigError, match="min_vram_ratio"):
        load_registry(tmp_path / "configs")


@pytest.mark.parametrize("quant_tok_s", [math.nan, math.inf])
def test_scorecard_ratio_is_valid_json(registry, quant_tok_s):
    card = build_scorecard(
        CandidateInputs(
            candidate="fp8_w8a8",
            model="m",
            suite=registry.suite,
            eval_limit=1,
            gate=_gate(registry, _full(registry)),
            accuracy={},
            baseline_tok_s=100.0,
            quant_tok_s=quant_tok_s,
        )
    )
    json.dumps(card, allow_nan=False)
