"""Each recipe builds the modifiers llm-compressor expects (checked against the fake)."""

from __future__ import annotations

import pytest

from qgate.quantize import _build_modifier


@pytest.fixture(autouse=True)
def fake_libraries(repo_root, monkeypatch):
    monkeypatch.syspath_prepend(str(repo_root / "tests" / "e2e" / "fake_gpu"))


@pytest.mark.parametrize(
    "recipe,expected",
    [
        ("fp8_w8a8", ["QuantizationModifier"]),
        ("int4_awq_w4a16", ["AWQModifier", "QuantizationModifier"]),
        ("int4_gptq_w4a16", ["GPTQModifier"]),
        ("nvfp4", ["QuantizationModifier"]),
    ],
)
def test_modifiers_per_recipe(registry, recipe, expected):
    built = _build_modifier(registry.recipe(recipe))
    modifiers = built if isinstance(built, list) else [built]
    assert [type(m).__name__ for m in modifiers] == expected


def test_group_size_reaches_the_scheme(registry):
    modifier = _build_modifier(registry.recipe("nvfp4"))
    assert modifier.kwargs["config_groups"]["group_0"].weights.group_size == 16
