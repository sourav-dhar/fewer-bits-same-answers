#!/usr/bin/env python3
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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qgate import hardware  # noqa: E402
from qgate.benchmark import BenchmarkProfile  # noqa: E402
from qgate.pipeline import run_gate  # noqa: E402
from qgate.registry import load_registry  # noqa: E402
from qgate.report import to_markdown, validate_scorecard, write_scorecard  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full quantization gate.")
    parser.add_argument("--model", required=True, help="model key from configs/models.yaml")
    parser.add_argument("--recipes", required=True,
                        help="comma-separated recipe names")
    parser.add_argument("--configs", default="configs", help="config directory")
    parser.add_argument("--results", default="results", help="output directory")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap documents per eval task for a fast gate")
    parser.add_argument("--dollars-per-hour", type=float, default=None,
                        help="GPU hourly rate for the cost figure; overrides hosts.yaml")
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--bench-prompts", type=int, default=64)
    parser.add_argument("--bench-input-len", type=int, default=512)
    parser.add_argument("--bench-output-len", type=int, default=256)
    parser.add_argument("--work-dir", default=None,
                        help="where to write intermediate checkpoints")
    parser.add_argument("--schema", default="results/scorecard.schema.json")
    args = parser.parse_args()

    registry = load_registry(args.configs)
    gpu = hardware.detect_gpu()
    print("Host:", hardware.describe(gpu, registry))

    recipe_names = [r.strip() for r in args.recipes.split(",") if r.strip()]
    profile = BenchmarkProfile(
        num_prompts=args.bench_prompts,
        input_len=args.bench_input_len,
        output_len=args.bench_output_len,
    )

    scorecards = run_gate(
        model_key=args.model,
        recipe_names=recipe_names,
        registry=registry,
        limit_override=args.limit,
        dollars_per_hour=args.dollars_per_hour,
        work_dir=args.work_dir,
        profile=profile,
        tensor_parallel_size=args.tp,
    )

    blocks = 0
    for card in scorecards:
        validate_scorecard(card, args.schema)
        stem = f"{card['model']}-{card['candidate']}"
        paths = write_scorecard(card, args.results, stem)
        print()
        print(to_markdown(card))
        print(f"\nwrote {paths['json']}")
        if card["verdict"]["decision"] == "BLOCK":
            blocks += 1

    print(f"\n{len(scorecards)} candidate(s), {blocks} BLOCK verdict(s).")
    return blocks


if __name__ == "__main__":
    raise SystemExit(main())
