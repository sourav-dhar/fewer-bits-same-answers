"""Fake llm-compressor: writes a marker recording which recipe built the checkpoint."""

import json
from pathlib import Path


def oneshot(model, recipe, output_dir, **kwargs):
    modifiers = recipe if isinstance(recipe, list) else [recipe]
    kinds = [type(m).__name__ for m in modifiers]
    name = Path(output_dir).name.split("-qwen")[0]
    for recipe_name in ("fp8_w8a8", "int4_awq_w4a16", "int4_gptq_w4a16", "nvfp4"):
        if Path(output_dir).name.endswith(recipe_name):
            name = recipe_name
    Path(output_dir, "fake_recipe.json").write_text(
        json.dumps({"recipe": name, "modifiers": kinds})
    )
