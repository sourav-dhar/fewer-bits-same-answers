"""Paired statistics: baseline and candidate answered the same questions (issue #8)."""

from __future__ import annotations

import pytest

from qgate.evaluate import leaf_tasks, outcomes_from_result
from qgate.gate import TaskDelta, evaluate_gate
from qgate.report import CandidateInputs, build_scorecard, to_markdown, validate_scorecard
from qgate.stats import compare


def _outcomes(pairs):
    return {f"q{i}": pair for i, pair in enumerate(pairs)}


def test_identical_answers_have_no_flips_and_a_zero_interval():
    same = _outcomes([(1.0, "0"), (0.0, "2")] * 50)
    result = compare(same, same)
    assert (result.n, result.flip_rate, result.drop) == (100, 0.0, 0.0)
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)


def test_flips_that_cancel_still_show_up():
    # Accuracy is unchanged, but every answer changed: the drop alone hides this.
    base = _outcomes([(1.0, "0"), (0.0, "1")] * 50)
    quant = _outcomes([(0.0, "1"), (1.0, "0")] * 50)
    result = compare(base, quant)
    assert result.drop == 0.0
    assert result.flip_rate == 100.0
    assert (result.worse, result.better) == (50, 50)


def test_drop_is_in_points_and_inside_its_interval():
    base = _outcomes([(1.0, "a")] * 100)
    quant = _outcomes([(1.0, "a")] * 90 + [(0.0, "b")] * 10)
    result = compare(base, quant)
    assert result.drop == pytest.approx(10.0)
    assert result.ci_low < 10.0 < result.ci_high
    assert result.ci_low > 0


def test_only_shared_questions_are_compared():
    result = compare({"q1": (1.0, "a"), "q2": (1.0, "a")}, {"q1": (0.0, "b")})
    assert result.n == 1


def test_no_shared_questions_is_no_evidence():
    assert compare({"q1": (1.0, "a")}, {"q2": (1.0, "a")}) is None


def test_group_tasks_resolve_to_their_leaves():
    groups = {"mmlu": ["stem", "law"], "stem": ["algebra", "physics"]}
    assert leaf_tasks({"group_subtasks": groups}, "mmlu") == ["algebra", "physics", "law"]
    assert leaf_tasks({"group_subtasks": groups}, "gsm8k") == ["gsm8k"]


def test_outcomes_use_the_metric_filter_and_the_chosen_answer():
    choice = lambda i, ll, text: (ll, False)  # noqa: E731
    result = {
        "samples": {
            "gsm8k": [
                {"doc_id": 0, "filter": "strict-match", "exact_match": 1, "filtered_resps": ["4"]},
                {
                    "doc_id": 0,
                    "filter": "flexible-extract",
                    "exact_match": 0,
                    "filtered_resps": ["5"],
                },
            ],
            "arc_challenge": [
                {
                    "doc_id": 7,
                    "filter": "none",
                    "acc_norm": 1.0,
                    "arguments": [("ctx", " no"), ("ctx", " a much longer answer")],
                    "filtered_resps": [choice(0, -3.0, ""), choice(1, -4.0, "")],
                }
            ],
        }
    }
    gsm = outcomes_from_result(result, "gsm8k", "exact_match,strict-match")
    assert gsm == {"gsm8k/0": (1.0, "4")}
    # acc_norm divides by answer length: -4/20 beats -3/2.
    arc = outcomes_from_result(result, "arc_challenge", "acc_norm")
    assert arc == {"arc_challenge/7": (1.0, "1")}


def test_scorecard_carries_and_renders_the_paired_evidence(registry, schema_path):
    deltas = [TaskDelta(t.id, 80.0, 79.0) for t in registry.suite.tasks]
    paired = compare(_outcomes([(1.0, "a")] * 100), _outcomes([(1.0, "a")] * 99 + [(0.0, "b")]))
    card = build_scorecard(
        CandidateInputs(
            candidate="fp8_w8a8",
            model="m",
            suite=registry.suite,
            eval_limit=100,
            gate=evaluate_gate(deltas, 2.0, 2.0, registry.suite, registry.gate),
            accuracy={"gsm8k": (80.0, 79.0, "exact_match,strict-match")},
            paired={"gsm8k": paired.as_dict()},
        )
    )
    validate_scorecard(card, schema_path)
    assert card["accuracy"]["tasks"][0]["paired"]["worse"] == 1
    assert "1.0% of 100" in to_markdown(card)
