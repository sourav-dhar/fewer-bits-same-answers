"""Regressions for issues #15 (biased sampling) and #16 (weak paired evidence)."""

from __future__ import annotations

import pytest

from qgate import benchmark, hardware, pipeline
from qgate.evaluate import normalise_answer, sample_indices
from qgate.isolate import StageError
from qgate.stats import compare


def test_sample_spans_the_whole_dataset_not_its_first_rows():
    picked = sample_indices("mmlu_pro", 12_032, 2000, seed=0)
    assert len(picked) == len(set(picked)) == 2000
    assert picked == sorted(picked)
    assert max(picked) > 11_000 and sum(i >= 6000 for i in picked) > 800


def test_sample_is_repeatable_and_depends_on_seed_and_task():
    assert sample_indices("a", 100, 10, 0) == sample_indices("a", 100, 10, 0)
    assert sample_indices("a", 100, 10, 0) != sample_indices("a", 100, 10, 1)
    assert sample_indices("a", 100, 10, 0) != sample_indices("b", 100, 10, 0)


@pytest.mark.parametrize("limit", [None, 100, 5000])
def test_a_limit_at_or_above_the_size_takes_everything(limit):
    assert sample_indices("t", 100, limit, 0) == list(range(100))


def test_wobble_in_a_fractional_score_is_not_right_to_wrong():
    base = {f"q{i}": (0.80, "0") for i in range(10)}
    quant = {f"q{i}": (0.79 if i % 2 else 0.81, "0") for i in range(10)}
    result = compare(base, quant)
    assert (result.worse, result.better) == (0, 0)
    assert compare({"q": (0.9, "a")}, {"q": (0.2, "b")}).worse == 1


@pytest.mark.parametrize("text", ["1,000", "$1000", "1000.", " 1000 "])
def test_equivalent_numbers_are_one_answer(text):
    assert normalise_answer(text) == "1000"


def _stage(registry, noisy=False, baseline_bench_fails=False):
    evals = []

    def stage(func, *args, **kwargs):
        if func.__name__ == "evaluate_checkpoint":
            evals.append(args[0])
            flipped = noisy and len(evals) == 2
            answers = {f"d{i}": (1.0, "b" if flipped and i == 0 else "a") for i in range(10)}
            tasks = [t.id for t in registry.suite.tasks]
            return pipeline.EvalScores(
                scores={t: 100.0 for t in tasks},
                n_docs={t: 10 for t in tasks},
                outcomes={t: answers for t in tasks},
            )
        if func.__name__ == "run_benchmark":
            quant = "qgate-" in args[0]
            if baseline_bench_fails and not quant:
                raise StageError("run_benchmark failed:\nTraceback\nRuntimeError: no memory")
            return benchmark.BenchmarkResult(
                200.0 if quant else 100.0, 1, 1.0, 8.0 if quant else 16.0, "nvidia-smi",
                benchmark.BenchmarkProfile(),
            )  # fmt: skip
        return None

    return stage


@pytest.fixture
def on_b200(monkeypatch):
    gpu = hardware.GpuInfo("NVIDIA B200", (10, 0), 180.0, 1)
    monkeypatch.setattr(pipeline.hardware, "detect_gpu", lambda: gpu)


def test_noise_floor_reports_how_often_the_full_model_disagrees_with_itself(
    registry, monkeypatch, on_b200
):
    monkeypatch.setattr(pipeline, "run_isolated", _stage(registry, noisy=True))
    [card] = pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8"], registry, noise_floor=True)
    assert {t["noise_flip_rate"] for t in card["accuracy"]["tasks"]} == {10.0}


def test_per_question_outcomes_are_handed_out_for_saving(registry, monkeypatch, on_b200):
    monkeypatch.setattr(pipeline, "run_isolated", _stage(registry))
    saved = {}
    pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8"], registry, on_outcomes=saved.__setitem__)
    assert set(saved) == {"baseline", "fp8_w8a8"}
    assert saved["fp8_w8a8"]["gsm8k"]["d0"] == (1.0, "a")


def test_a_failed_baseline_benchmark_says_why_on_the_card(registry, monkeypatch, on_b200):
    monkeypatch.setattr(pipeline, "run_isolated", _stage(registry, baseline_bench_fails=True))
    [card] = pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8"], registry)
    assert card["verdict"]["decision"] == "BLOCK"
    assert any("no memory" in f for f in card["verdict"]["failures"])


def test_paired_evidence_that_disagrees_with_the_scores_is_flagged(registry, monkeypatch, on_b200):
    healthy = _stage(registry)

    def stage(func, *args, **kwargs):
        out = healthy(func, *args, **kwargs)
        if func.__name__ == "evaluate_checkpoint":
            out.n_docs = {t: 99 for t in out.n_docs}
        return out

    monkeypatch.setattr(pipeline, "run_isolated", stage)
    [card] = pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8"], registry)
    assert any("gsm8k" in w for w in card["warnings"])
