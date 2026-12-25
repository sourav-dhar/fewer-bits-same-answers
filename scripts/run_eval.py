#!/usr/bin/env python3
"""Evaluate one checkpoint on the suite and print per-task scores.

Example::

    python scripts/run_eval.py --checkpoint checkpoints/llama-3.1-8b-fp8 --limit 500

Scores print in percentage points. Use ``--limit`` for a fast pass; omit it to use each
task's own limit from configs/eval_suite.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qgate.evaluate import evaluate_checkpoint  # noqa: E402
from qgate.registry import load_registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate one checkpoint on the suite.")
    parser.add_argument("--checkpoint", required=True, help="HF id or local checkpoint path")
    parser.add_argument("--configs", default="configs", help="config directory")
    parser.add_argument(
        "--limit", type=int, default=None, help="cap documents per task; overrides per-task limits"
    )
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--out", default=None, help="optional path to write scores JSON")
    args = parser.parse_args()

    registry = load_registry(args.configs)
    scores = evaluate_checkpoint(
        args.checkpoint,
        registry.suite,
        limit_override=args.limit,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
    )

    print(f"lm-eval version: {scores.harness_version}")
    print(f"{'task':<28} {'score (pts)':>12} {'n_docs':>8}  metric")
    for task in registry.suite.tasks:
        if task.id not in scores.scores:
            continue
        print(
            f"{task.id:<28} {scores.scores[task.id]:>12.2f} "
            f"{scores.n_docs.get(task.id, 0):>8}  {scores.metrics.get(task.id, '')}"
        )

    if args.out:
        payload = {
            "checkpoint": args.checkpoint,
            "harness_version": scores.harness_version,
            "scores": scores.scores,
            "metrics": scores.metrics,
            "n_docs": scores.n_docs,
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
