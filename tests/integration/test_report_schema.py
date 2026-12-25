"""The scorecard schema and the reference-vs-measured labelling.

A built scorecard validates against the schema. The shipped example validates too. Every
numeric cell carries a ``kind`` label, and the reference rows are tagged ``reference`` so
a published precedent is never presented as this run's measurement. An unsupported
candidate carries no measured cells.
"""

from __future__ import annotations

import json

from qgate.gate import TaskDelta, evaluate_gate
from qgate.report import (
    MEASURED,
    REFERENCE,
    CandidateInputs,
    build_scorecard,
    to_html_card,
    to_markdown,
    validate_scorecard,
)


def _ship_card(registry):
    deltas = [TaskDelta(t.id, 80.0, 79.7) for t in registry.suite.tasks]
    gate = evaluate_gate(deltas, 1.9, 2.0, registry.suite, registry.gate)
    accuracy = {t.id: (80.0, 79.7, t.metric) for t in registry.suite.tasks}
    inp = CandidateInputs(
        candidate="fp8_w8a8",
        model="llama-3.1-8b",
        suite=registry.suite,
        eval_limit=500,
        gate=gate,
        accuracy=accuracy,
        baseline_tok_s=100.0,
        quant_tok_s=190.0,
        baseline_vram_gb=16.0,
        quant_vram_gb=8.0,
        baseline_cost=1.0,
        quant_cost=0.5,
        supported=True,
        stack={"vllm": "x"},
        host={"detected": "test"},
    )
    return build_scorecard(inp)


def test_built_scorecard_validates(registry, schema_path):
    card = _ship_card(registry)
    validate_scorecard(card, schema_path)
    assert card["verdict"]["decision"] == "SHIP"


def test_every_accuracy_cell_is_labelled(registry, schema_path):
    card = _ship_card(registry)
    for task in card["accuracy"]["tasks"]:
        assert task["baseline"]["kind"] == MEASURED
        assert task["quant"]["kind"] == MEASURED
    # Efficiency cells are measured too when a run produced them.
    eff = card["efficiency"]
    assert eff["throughput_tok_s"]["baseline"]["kind"] == MEASURED
    assert eff["throughput_tok_s"]["ratio"] is not None


def test_reference_rows_are_labelled_reference(registry, schema_path):
    card = _ship_card(registry)
    assert card["references"], "an FP8 card should carry the published FP8 reference"
    for ref in card["references"]:
        assert ref["value"]["kind"] == REFERENCE
        assert ref["source"], "a reference must carry its source"


def test_unsupported_card_has_no_measured_cells(registry, schema_path):
    gate = evaluate_gate([], None, None, registry.suite, registry.gate, supported=False)
    inp = CandidateInputs(
        candidate="nvfp4",
        model="llama-3.1-8b",
        suite=registry.suite,
        eval_limit=500,
        gate=gate,
        accuracy={},
        supported=False,
        stack={},
        host={"detected": "H100 (not Blackwell)"},
    )
    card = build_scorecard(inp)
    validate_scorecard(card, schema_path)
    assert card["verdict"]["decision"] == "UNSUPPORTED"
    # No accuracy tasks, and efficiency cells are not_measured.
    assert card["accuracy"]["tasks"] == []
    for name in ("throughput_tok_s", "peak_vram_gb", "cost_per_1m_tokens_usd"):
        assert card["efficiency"][name]["baseline"]["kind"] == "not_measured"


def test_shipped_example_validates(repo_root, schema_path):
    example = repo_root / "results" / "example_scorecard.json"
    card = json.loads(example.read_text())
    validate_scorecard(card, schema_path)
    # The example is clearly marked synthetic and never claims a measured number.
    assert card.get("synthetic") is True
    for task in card["accuracy"]["tasks"]:
        assert task["baseline"]["kind"] == "synthetic"


def test_renderers_run(registry):
    card = _ship_card(registry)
    md = to_markdown(card)
    assert "Scorecard" in md and "Verdict: SHIP" in md
    html = to_html_card(card)
    assert html.strip().startswith("<div") and "SHIP" in html


def test_every_committed_scorecard_validates(repo_root, schema_path):
    cards = list((repo_root / "results").glob("*/*.json"))
    assert cards, "the rehearsal cards should be present"
    for path in cards:
        data = json.loads(path.read_text())
        if "verdict" in data:
            validate_scorecard(data, schema_path)
