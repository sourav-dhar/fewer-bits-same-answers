#!/usr/bin/env python3
"""Quantize one model with one recipe.

Example::

    python scripts/run_quant.py --model llama-3.1-8b --recipe fp8_w8a8 \
        --output checkpoints/llama-3.1-8b-fp8

The Hugging Face token, if a model needs one, is read from the ``HF_TOKEN`` environment
variable by transformers itself. This script never reads or prints it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qgate.quantize import quantize_model  # noqa: E402
from qgate.registry import load_registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantize one model with one recipe.")
    parser.add_argument("--model", required=True, help="model key from configs/models.yaml")
    parser.add_argument("--recipe", required=True, help="recipe name from configs/recipes/")
    parser.add_argument("--output", required=True, help="output checkpoint directory")
    parser.add_argument("--configs", default="configs", help="config directory")
    parser.add_argument("--device-map", default="auto", help="from_pretrained device_map")
    args = parser.parse_args()

    registry = load_registry(args.configs)
    model = registry.model(args.model)
    recipe = registry.recipe(args.recipe)

    print(f"Quantizing {model.hf_id} with recipe {recipe.name} ({recipe.label})")
    if recipe.requires_blackwell:
        print(
            "  note: this recipe targets Blackwell (NVFP4); a non-Blackwell host may "
            "produce a checkpoint that only serves on Blackwell."
        )
    result = quantize_model(model.hf_id, recipe, args.output, device_map=args.device_map)
    print(f"  calibrated: {result.calibrated} ({result.num_calibration_samples} samples)")
    print(f"  checkpoint: {result.checkpoint_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
