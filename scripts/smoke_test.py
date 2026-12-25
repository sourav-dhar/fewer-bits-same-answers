#!/usr/bin/env python3
"""A tiny end-to-end that proves the wiring before a GPU run.

Two modes, picked automatically:

* No GPU (or ``--no-gpu``): exercise the parts that do not need CUDA. Load every config,
  run the gate decision on a synthetic scorecard, build a scorecard, and validate it and
  the shipped example against the JSON schema. This is what CI runs on every pull request;
  a BLOCK on the synthetic reasoning-breach case fails the check.

* GPU present: additionally quantize a small model with FP8 and evaluate 50 samples of one
  task, to prove the real quantize and eval path is wired. This is slow the first time
  (a model download) but small.

The point is to catch a broken import or a config typo in seconds, without waiting for a
full gate run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qgate import hardware  # noqa: E402
from qgate.gate import TaskDelta, evaluate_gate  # noqa: E402
from qgate.registry import load_registry  # noqa: E402
from qgate.report import (  # noqa: E402
    CandidateInputs,
    build_scorecard,
    validate_scorecard,
)

SMALL_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def wiring_checks(configs: str, schema: str) -> None:
    """Config load, a gate decision both ways, report build, schema validation."""

    registry = load_registry(configs)
    print(
        f"[ok] loaded {len(registry.models)} models, "
        f"{len(registry.recipes)} recipes, {len(registry.hosts)} hosts, "
        f"{len(registry.suite.tasks)} eval tasks"
    )

    # A small, uniform drop with strong efficiency should SHIP.
    good = [TaskDelta(t.id, baseline=80.0, quant=79.7) for t in registry.suite.tasks]
    ship = evaluate_gate(
        good, throughput_ratio=1.9, vram_ratio=2.0, suite=registry.suite, policy=registry.gate
    )
    assert ship.verdict == "SHIP", f"expected SHIP, got {ship.verdict}: {ship.failures}"
    print(f"[ok] gate ships a sub-1-point drop with strong efficiency ({ship.verdict})")

    # A reasoning task past the threshold must BLOCK even with strong efficiency.
    reasoning = next(t for t in registry.suite.tasks if t.is_reasoning)
    bad = []
    for t in registry.suite.tasks:
        if t.id == reasoning.id:
            bad.append(TaskDelta(t.id, baseline=60.0, quant=45.0))  # 15-pt drop
        else:
            bad.append(TaskDelta(t.id, baseline=80.0, quant=79.8))
    block = evaluate_gate(
        bad, throughput_ratio=1.9, vram_ratio=2.0, suite=registry.suite, policy=registry.gate
    )
    assert block.verdict == "BLOCK", f"expected BLOCK, got {block.verdict}"
    assert not block.accuracy_pass
    print(f"[ok] gate blocks a hard-reasoning breach ({block.verdict}: {block.binding_constraint})")

    # Build a scorecard from the SHIP case and validate it against the schema.
    accuracy = {t.id: (80.0, 79.7, t.metric) for t in registry.suite.tasks}
    inp = CandidateInputs(
        candidate="fp8_w8a8",
        model="smoke",
        suite=registry.suite,
        eval_limit=50,
        gate=ship,
        accuracy=accuracy,
        baseline_tok_s=100.0,
        quant_tok_s=190.0,
        baseline_vram_gb=16.0,
        quant_vram_gb=8.0,
        supported=True,
        stack={"note": "smoke"},
        host={"detected": "smoke"},
    )
    card = build_scorecard(inp)
    validate_scorecard(card, schema)
    print("[ok] built a scorecard and validated it against the schema")

    # The shipped example must also validate.
    import json

    example = Path("results/example_scorecard.json")
    if example.exists():
        validate_scorecard(json.loads(example.read_text()), schema)
        print("[ok] results/example_scorecard.json validates against the schema")


def gpu_check(configs: str) -> None:
    """A tiny real quantize + 50-sample eval, only when a GPU is present."""

    import tempfile

    from qgate.evaluate import evaluate_checkpoint
    from qgate.quantize import quantize_model
    from qgate.registry import Calibration, RecipeSpec

    registry = load_registry(configs)
    fp8 = registry.recipe("fp8_w8a8")
    # For the smoke model, use dynamic FP8 so no calibration download is needed.
    smoke_recipe = RecipeSpec(
        name="fp8_smoke",
        label="FP8 dynamic (smoke)",
        method="quantization",
        scheme="FP8_DYNAMIC",
        targets=fp8.targets,
        ignore=fp8.ignore,
        group_size=None,
        requires_blackwell=False,
        calibration=Calibration(num_samples=0),
    )
    tmp = tempfile.mkdtemp(prefix="qgate-smoke-")
    ckpt = Path(tmp) / "smol-fp8"
    print(f"[..] quantizing {SMALL_MODEL} with FP8 dynamic")
    quantize_model(SMALL_MODEL, smoke_recipe, ckpt)
    print(f"[ok] wrote checkpoint {ckpt}")

    one_task = [registry.suite.task("gsm8k")]
    print("[..] evaluating 50 samples of gsm8k on the quantized checkpoint")
    scores = evaluate_checkpoint(
        str(ckpt), registry.suite, tasks=one_task, limit_override=50, max_model_len=2048
    )
    print(f"[ok] gsm8k (50 samples): {scores.scores.get('gsm8k', float('nan')):.2f} pts")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test the gate wiring.")
    parser.add_argument("--configs", default="configs")
    parser.add_argument("--schema", default="results/scorecard.schema.json")
    parser.add_argument(
        "--no-gpu", action="store_true", help="skip the GPU quantize+eval even if a GPU is present"
    )
    args = parser.parse_args()

    wiring_checks(args.configs, args.schema)

    gpu = None if args.no_gpu else hardware.detect_gpu()
    if gpu is None:
        print("[skip] no GPU used; wiring checks passed. Run on a GPU for the full path.")
    else:
        print(f"[..] GPU detected: {gpu.name}; running the tiny real path")
        gpu_check(args.configs)

    print("\nsmoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
