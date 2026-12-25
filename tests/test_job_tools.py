"""The measured-run tooling: CLI overrides, the open suite and log collection."""

from __future__ import annotations

import base64
import importlib.util

import pytest

from qgate import benchmark
from qgate.cli import with_calibration_samples
from qgate.registry import load_registry


@pytest.fixture(scope="module")
def collect(repo_root):
    spec = importlib.util.spec_from_file_location("collect", repo_root / "scripts/collect_job.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _block(name: str, payload: bytes) -> str:
    return f"<<<QGATE_FILE {name}>>>\n{base64.b64encode(payload).decode()}\n<<<QGATE_END>>>\n"


def test_later_copy_wins_and_noise_is_ignored(collect):
    log = "starting\n" + _block("a.json", b'{"v": 1}') + "noise\n" + _block("a.json", b'{"v": 2}')
    assert collect.extract(log) == {"a.json": b'{"v": 2}'}


def test_truncated_block_keeps_the_earlier_good_copy(collect):
    log = _block("a.json", b'{"v": 1}') + _block("a.json", b'{"v": ')
    assert collect.extract(log) == {"a.json": b'{"v": 1}'}


def test_open_suite_drops_only_the_gated_task(configs_dir):
    default = {t.id for t in load_registry(configs_dir).suite.tasks}
    opened = load_registry(configs_dir, suite_file="eval_suite_open.yaml").suite
    assert default - {t.id for t in opened.tasks} == {"gpqa_main_zeroshot"}
    assert opened.task("mmlu").subtasks == 57


def test_calibration_override_applies_to_every_recipe(registry):
    changed = with_calibration_samples(registry, 16)
    assert {r.calibration.num_samples for r in changed.recipes.values()} == {16}
    assert registry.recipes["fp8_w8a8"].calibration.num_samples == 512


def test_zero_kv_cache_leaves_vllm_to_preallocate():
    profile = benchmark.BenchmarkProfile(kv_cache_gb=None)
    assert "kv_cache_memory_bytes" not in benchmark.engine_kwargs("c", profile, 1, 0.9, 784)
