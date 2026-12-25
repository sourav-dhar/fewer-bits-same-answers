"""Regressions for issues #3 to #7: measurement, host support, packaging and recipes."""

from __future__ import annotations

import importlib
import math
import os
import signal

import pytest

from qgate import benchmark, hardware, pipeline
from qgate.evaluate import per_subtask_limit
from qgate.isolate import StageError, run_isolated


def _gpu(name, cc):
    return hardware.GpuInfo(name, cc, 80.0, 1)


def _fake_stage(registry, vram_source="nvidia-smi", fail_recipe=None):
    """Stand in for the GPU stages: a quant that is faster and smaller, same answers."""

    def stage(func, *args, **kwargs):
        if func.__name__ == "quantize_model" and args[1].name == fail_recipe:
            raise StageError("quantize_model failed:\nTraceback\nRuntimeError: out of memory")
        if func.__name__ == "evaluate_checkpoint":
            return pipeline.EvalScores(scores={t.id: 80.0 for t in registry.suite.tasks})
        if func.__name__ == "run_benchmark":
            quant = "qgate-" in args[0]
            return benchmark.BenchmarkResult(
                tokens_per_second=200.0 if quant else 100.0,
                total_output_tokens=1,
                wall_seconds=1.0,
                peak_vram_gb=8.0 if quant else 16.0,
                vram_source=vram_source,
                profile=benchmark.BenchmarkProfile(),
            )
        return None

    return stage


@pytest.fixture
def on_b200(monkeypatch):
    monkeypatch.setattr(pipeline.hardware, "detect_gpu", lambda: _gpu("NVIDIA B200", (10, 0)))


def test_stage_runs_in_another_process():
    assert run_isolated(os.getpid) != os.getpid()


def test_stage_returns_value():
    assert run_isolated(math.hypot, 3, 4) == 5


def test_stage_failure_is_reported_with_cause():
    with pytest.raises(StageError, match="ValueError"):
        run_isolated(math.sqrt, -1)


def test_stage_that_dies_silently_is_an_error():
    with pytest.raises(StageError, match="without a result"):
        run_isolated(signal.raise_signal, signal.SIGKILL)


def test_benchmark_pins_the_kv_cache():
    profile = benchmark.BenchmarkProfile(kv_cache_gb=4.0)
    kwargs = benchmark.engine_kwargs("ckpt", profile, 1, 0.9, 784)
    assert kwargs["kv_cache_memory_bytes"] == 4 * 1024**3
    assert kwargs["enable_prefix_caching"] is False


def test_vram_from_the_torch_fallback_is_not_a_measurement(registry, monkeypatch, on_b200):
    monkeypatch.setattr(pipeline, "run_isolated", _fake_stage(registry, vram_source="torch"))
    [card] = pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8"], registry)
    assert card["verdict"]["decision"] == "BLOCK"
    assert "VRAM not measured" in card["verdict"]["failures"]
    assert card["efficiency"]["peak_vram_gb"]["quant"]["kind"] == "not_measured"


@pytest.mark.parametrize(
    "name,cc,key",
    [
        ("NVIDIA H100 80GB HBM3", (9, 0), "h100-sxm"),
        ("NVIDIA B200", (10, 0), "b200"),
        ("NVIDIA L4", (8, 9), None),
    ],
)
def test_host_matching(registry, name, cc, key):
    host = hardware.match_host(_gpu(name, cc), registry)
    assert (host.key if host else None) == key


def test_fp8_is_unsupported_below_compute_capability_8_9():
    assert not hardware.recipe_supported(False, _gpu("Tesla T4", (7, 5)), requires_fp8=True)
    assert hardware.recipe_supported(False, _gpu("NVIDIA L4", (8, 9)), requires_fp8=True)
    assert hardware.recipe_supported(False, _gpu("Tesla T4", (7, 5)))


def test_no_gpu_reports_unsupported_without_running_any_stage(registry, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no stage may run without a GPU")

    monkeypatch.setattr(pipeline.hardware, "detect_gpu", lambda: None)
    monkeypatch.setattr(pipeline, "run_isolated", forbidden)
    cards = pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8", "nvfp4"], registry)
    assert [c["verdict"]["decision"] for c in cards] == ["UNSUPPORTED", "UNSUPPORTED"]


def test_a_failed_stage_blocks_that_candidate_only(registry, monkeypatch, on_b200):
    stage = _fake_stage(registry, fail_recipe="int4_awq_w4a16")
    monkeypatch.setattr(pipeline, "run_isolated", stage)
    seen = []
    cards = pipeline.run_gate(
        "llama-3.1-8b", ["int4_awq_w4a16", "fp8_w8a8"], registry, on_scorecard=seen.append
    )
    assert [c["verdict"]["decision"] for c in cards] == ["BLOCK", "SHIP"]
    assert "out of memory" in cards[0]["verdict"]["binding_constraint"]
    assert seen == cards


def test_console_script_target_imports(repo_root):
    tomllib = pytest.importorskip("tomllib")  # Python 3.11 and newer
    project = tomllib.loads((repo_root / "pyproject.toml").read_text())["project"]
    module, func = project["scripts"]["qgate-gate"].split(":")
    assert module.startswith("qgate."), "only the qgate package is installed"
    assert callable(getattr(importlib.import_module(module), func))


@pytest.mark.parametrize(
    "limit,subtasks,expected", [(1000, 57, 18), (500, 1, 500), (10, 57, 1), (None, 57, None)]
)
def test_group_task_limit_is_split_across_subtasks(limit, subtasks, expected):
    assert per_subtask_limit(limit, subtasks) == expected


def test_benchmark_prompts_have_exactly_the_requested_token_count():
    class Tokenizer:
        vocab_size = 32000

    profile = benchmark.BenchmarkProfile(num_prompts=3, input_len=512)
    prompts = benchmark._synthetic_prompts(profile, Tokenizer())
    assert [len(p["prompt_token_ids"]) for p in prompts] == [512, 512, 512]


def test_a_failed_benchmark_keeps_the_accuracy_already_measured(registry, monkeypatch, on_b200):
    healthy = _fake_stage(registry)

    def stage(func, *args, **kwargs):
        if func.__name__ == "run_benchmark" and "qgate-" in args[0]:
            raise StageError("run_benchmark failed:\nTraceback\nRuntimeError: engine died")
        return healthy(func, *args, **kwargs)

    monkeypatch.setattr(pipeline, "run_isolated", stage)
    [card] = pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8"], registry)
    assert card["verdict"]["decision"] == "BLOCK"
    assert len(card["accuracy"]["tasks"]) == len(registry.suite.tasks)
    assert any("engine died" in f for f in card["verdict"]["failures"])


def test_each_task_records_how_many_documents_were_scored(registry, monkeypatch, on_b200):
    healthy = _fake_stage(registry)

    def stage(func, *args, **kwargs):
        out = healthy(func, *args, **kwargs)
        if func.__name__ == "evaluate_checkpoint":
            out.n_docs = {t.id: 7 for t in registry.suite.tasks}
        return out

    monkeypatch.setattr(pipeline, "run_isolated", stage)
    [card] = pipeline.run_gate("llama-3.1-8b", ["fp8_w8a8"], registry)
    assert {t["n_docs"] for t in card["accuracy"]["tasks"]} == {7}
