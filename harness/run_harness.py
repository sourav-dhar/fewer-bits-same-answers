#!/usr/bin/env python3
"""The measurement harness: the throughput, VRAM, and cost numbers, on real hardware.

The accuracy side of the gate lives in lm-evaluation-harness. This is the efficiency
side. Point it at a served checkpoint and it drives vLLM at a fixed request profile,
samples peak device memory while the run is in flight, and computes the dollars-per-token
figure from the measured throughput and a GPU rate you supply.

Every number this prints came out of a run on the machine you ran it on. Nothing here is a
default or a quoted figure. If there is no GPU, the harness says so and exits without
inventing a measurement. If you do not pass a GPU rate, the cost line stays blank rather
than guessing a price.

Example::

    python harness/run_harness.py --checkpoint meta-llama/Llama-3.1-8B-Instruct \
        --dollars-per-hour 2.50 --out results/baseline_efficiency.json

    python harness/run_harness.py --checkpoint checkpoints/llama-3.1-8b-fp8 \
        --dollars-per-hour 2.50 --out results/fp8_efficiency.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qgate import hardware  # noqa: E402
from qgate.benchmark import BenchmarkProfile, run_benchmark  # noqa: E402
from qgate.cost import dollars_per_million_tokens  # noqa: E402
from qgate.registry import load_registry  # noqa: E402
from qgate.versions import resolved_stack  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure throughput, peak VRAM, and cost for one checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, help="HF id or local checkpoint path")
    parser.add_argument("--configs", default="configs")
    parser.add_argument(
        "--dollars-per-hour",
        type=float,
        default=None,
        help="GPU hourly rate for the cost figure; leave unset to skip cost",
    )
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument(
        "--kv-cache-gb", type=float, default=4.0, help="KV cache size; 0 lets vLLM preallocate"
    )
    parser.add_argument("--out", default=None, help="optional path to write the JSON")
    args = parser.parse_args()

    registry = load_registry(args.configs)
    gpu = hardware.detect_gpu()
    print("Host:", hardware.describe(gpu, registry))

    if gpu is None:
        print(
            "No CUDA GPU detected. The harness measures on real hardware and will not "
            "invent a throughput or VRAM number. Run this on a GPU host."
        )
        return 2

    profile = BenchmarkProfile(
        num_prompts=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        kv_cache_gb=args.kv_cache_gb or None,
    )
    print(
        f"Benchmarking {args.checkpoint} at "
        f"{profile.num_prompts} prompts x {profile.input_len}->{profile.output_len} tokens"
    )

    result = run_benchmark(
        args.checkpoint,
        profile=profile,
        tensor_parallel_size=args.tp,
    )

    cost = None
    if args.dollars_per_hour is not None and result.tokens_per_second > 0:
        cost = dollars_per_million_tokens(args.dollars_per_hour, result.tokens_per_second)

    print(f"\n  throughput:  {result.tokens_per_second:.2f} tok/s   [measured]")
    print(f"  peak VRAM:   {result.peak_vram_gb:.2f} GB   [measured, source={result.vram_source}]")
    if cost is not None:
        print(
            f"  cost:        ${cost:.4f} / 1M tokens   "
            f"[computed from measured tok/s and ${args.dollars_per_hour}/hr]"
        )
    else:
        print("  cost:        (set --dollars-per-hour to compute this from the measured tok/s)")

    payload = {
        "checkpoint": args.checkpoint,
        "stack": resolved_stack(),
        "host": {
            "detected": gpu.name,
            "compute_capability": gpu.cc_str,
        },
        "profile": {
            "num_prompts": profile.num_prompts,
            "input_len": profile.input_len,
            "output_len": profile.output_len,
            "kv_cache_gb": profile.kv_cache_gb,
        },
        "throughput_tok_s": {"value": result.tokens_per_second, "kind": "measured"},
        "peak_vram_gb": {
            "value": result.peak_vram_gb,
            "kind": "measured",
            "source": result.vram_source,
        },
        "cost_per_1m_tokens_usd": (
            {"value": cost, "kind": "measured"}
            if cost is not None
            else {"value": None, "kind": "not_measured"}
        ),
        "wall_seconds": result.wall_seconds,
        "total_output_tokens": result.total_output_tokens,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
