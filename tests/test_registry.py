"""Config loading and validation.

The registry loads every YAML into typed objects, and an unknown model, recipe, or host
id raises a clear error rather than failing deep inside a run. The four recipes named in
the SPEC must all be present, and the NVFP4 recipe must be marked Blackwell-only.
"""

from __future__ import annotations

import pytest

from qgate.registry import ConfigError, load_registry


def test_loads_expected_models(registry):
    for key in ("llama-4-scout", "llama-4-maverick", "llama-3.1-8b", "glm-4.6"):
        assert key in registry.models
    # Two models are runnable on a single GPU by default.
    defaults = [m.key for m in registry.models.values() if m.default]
    assert "llama-4-scout" in defaults
    assert "llama-3.1-8b" in defaults


def test_loads_four_recipes(registry):
    for name in ("fp8_w8a8", "int4_awq_w4a16", "int4_gptq_w4a16", "nvfp4"):
        assert name in registry.recipes
    assert registry.recipes["nvfp4"].requires_blackwell is True
    assert registry.recipes["fp8_w8a8"].requires_blackwell is False


def test_recipe_methods(registry):
    assert registry.recipes["fp8_w8a8"].method == "quantization"
    assert registry.recipes["int4_awq_w4a16"].method == "awq"
    assert registry.recipes["int4_gptq_w4a16"].method == "gptq"
    assert registry.recipes["int4_gptq_w4a16"].dampening_frac == 0.01


def test_eval_suite_has_a_hard_reasoning_task(registry):
    reasoning = [t for t in registry.suite.tasks if t.is_reasoning]
    assert reasoning, "the gate needs at least one reasoning task"
    ids = {t.id for t in reasoning}
    # A hard reasoning task beyond GSM8K must be present (FACTS.md section 5).
    assert "leaderboard_mmlu_pro" in ids or "gpqa_main_zeroshot" in ids


def test_gate_thresholds(registry):
    gate = registry.gate
    assert gate.overall_average_drop_max == 1.0
    assert gate.reasoning_task_drop_max == 1.0
    assert gate.general_task_drop_max == 2.0
    assert gate.min_throughput_ratio == 1.3
    assert gate.min_vram_ratio == 1.3


def test_hosts_flag_fp4_support(registry):
    assert registry.hosts["h100-sxm"].fp8 is True
    assert registry.hosts["h100-sxm"].fp4 is False
    assert registry.hosts["b200"].fp4 is True
    assert registry.hosts["b200"].cc_tuple[0] >= 10


def test_unknown_ids_raise_clear_errors(registry):
    with pytest.raises(ConfigError) as exc:
        registry.model("no-such-model")
    assert "unknown model" in str(exc.value)
    with pytest.raises(ConfigError):
        registry.recipe("no-such-recipe")
    with pytest.raises(ConfigError):
        registry.host("no-such-host")


def test_missing_config_dir_raises():
    with pytest.raises(ConfigError):
        load_registry("does-not-exist")
