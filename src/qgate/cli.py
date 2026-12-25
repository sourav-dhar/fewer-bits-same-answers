"""The full pipeline: baseline -> quantize -> eval -> benchmark -> gate -> report.

Example (single-GPU default)::

    python scripts/run_gate.py --model llama-4-scout \
        --recipes fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16 --limit 500

The NVFP4 variant, on a Blackwell host::

    python scripts/run_gate.py --model llama-4-scout --recipes nvfp4 --limit 500

One scorecard per recipe lands in ``results/`` as JSON, Markdown, and a self-contained
HTML card. The process exit code is the number of BLOCK verdicts, so CI can fail on a
block. UNSUPPORTED verdicts (for example NVFP4 on a non-Blackwell host) do not count as a
block.
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path

from . import hardware
from .benchmark import BenchmarkProfile
from .pipeline import run_gate
from .registry import Registry, load_registry
from .report import to_markdown, validate_scorecard, write_scorecard


def with_calibration_samples(registry: Registry, samples: int) -> Registry:
    """Return a registry whose recipes all calibrate on ``samples`` documents."""

    recipes = {
        name: replace(recipe, calibration=replace(recipe.calibration, num_samples=samples))
        for name, recipe in registry.recipes.items()
    }
    return replace(registry, recipes=recipes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full quantization gate.")
    parser.add_argument("--model", required=True, help="model key from configs/models.yaml")
    parser.add_argument("--recipes", required=True, help="comma-separated recipe names")
    parser.add_argument("--configs", default="configs", help="config directory")
    parser.add_argument("--results", default="results", help="output directory")
    parser.add_argument(
        "--limit", type=int, default=None, help="cap documents per eval task for a fast gate"
    )
    parser.add_argument(
        "--dollars-per-hour",
        type=float,
        default=None,
        help="GPU hourly rate for the cost figure; overrides hosts.yaml",
    )
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--bench-prompts", type=int, default=64)
    parser.add_argument("--bench-input-len", type=int, default=512)
    parser.add_argument("--bench-output-len", type=int, default=256)
    parser.add_argument(
        "--kv-cache-gb",
        type=float,
        default=4.0,
        help="KV cache pinned for both sides; 0 lets vLLM preallocate",
    )
    parser.add_argument(
        "--suite", default="eval_suite.yaml", help="eval suite file inside the config directory"
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=None,
        help="override every recipe's calibration sample count",
    )
    parser.add_argument(
        "--noise-floor",
        action="store_true",
        help="score the full model twice to see how often it disagrees with itself",
    )
    parser.add_argument("--work-dir", default=None, help="where to write intermediate checkpoints")
    parser.add_argument("--schema", default="results/scorecard.schema.json")
    args = parser.parse_args()

    registry = load_registry(args.configs, suite_file=args.suite)
    if args.calibration_samples is not None:
        registry = with_calibration_samples(registry, args.calibration_samples)
    gpu = hardware.detect_gpu()
    print("Host:", hardware.describe(gpu, registry))

    recipe_names = [r.strip() for r in args.recipes.split(",") if r.strip()]
    profile = BenchmarkProfile(
        num_prompts=args.bench_prompts,
        input_len=args.bench_input_len,
        output_len=args.bench_output_len,
        kv_cache_gb=args.kv_cache_gb or None,
    )

    def emit(card: dict) -> None:
        validate_scorecard(card, args.schema)
        stem = f"{card['model']}-{card['candidate']}"
        paths = write_scorecard(card, args.results, stem)
        print()
        print(to_markdown(card))
        print(f"\nwrote {paths['json']}", flush=True)

    def keep_outcomes(name: str, outcomes: dict) -> None:
        # Per-question (score, answer) pairs, so a result can be audited without a rerun.
        path = Path(args.results) / f"{args.model}-{name}.outcomes.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(outcomes, sort_keys=True).encode(), mtime=0))

    scorecards = run_gate(
        model_key=args.model,
        recipe_names=recipe_names,
        registry=registry,
        limit_override=args.limit,
        dollars_per_hour=args.dollars_per_hour,
        work_dir=args.work_dir,
        profile=profile,
        tensor_parallel_size=args.tp,
        on_scorecard=emit,
        on_outcomes=keep_outcomes,
        noise_floor=args.noise_floor,
    )

    blocks = sum(card["verdict"]["decision"] == "BLOCK" for card in scorecards)
    print(f"\n{len(scorecards)} candidate(s), {blocks} BLOCK verdict(s).")
    return blocks
