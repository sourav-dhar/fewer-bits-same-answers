"""The full pipeline: baseline -> quantize -> eval -> benchmark -> gate -> report.

``run_candidate`` runs one recipe end to end and returns a scorecard dict. ``run_gate``
runs the baseline once, then loops the recipes, reusing the baseline eval and benchmark
across every candidate.

The one true sequence is enforced here by call order: the baseline is evaluated and
benchmarked before any candidate; each candidate is quantized before it is benchmarked;
the benchmark feeds the gate; the gate feeds the report. A candidate whose format is
unsupported on the detected GPU is reported without a quantize or a run, tagged
UNSUPPORTED, so the harness never claims a failure it did not measure.

The GPU work (quantize, eval, benchmark) is sequential by construction: one GPU runs one
job at a time, so we do not pretend to fan candidates out in parallel on a single host.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import benchmark as bench
from . import hardware
from .cost import dollars_per_million_tokens
from .evaluate import EvalScores, evaluate_checkpoint
from .gate import BLOCK, GateResult, TaskDelta, evaluate_gate
from .isolate import StageError, run_isolated
from .quantize import quantize_model
from .registry import ModelSpec, RecipeSpec, Registry
from .report import CandidateInputs, build_scorecard
from .stats import compare
from .versions import resolved_stack


@dataclass
class BaselineMeasurements:
    """The baseline eval and benchmark, measured once and reused per candidate."""

    scores: EvalScores
    tok_s: float | None
    vram_gb: float | None
    cost: float | None
    # Why the baseline benchmark failed, if it did.
    error: str | None = None
    # task id -> percent of answers the full model changed between two runs of itself
    noise: dict[str, float] | None = None


def _host_rate(
    registry: Registry, gpu: hardware.GpuInfo | None, dollars_per_hour: float | None
) -> float | None:
    """Resolve the GPU hourly rate: an explicit override wins, else the matched host."""

    if dollars_per_hour is not None:
        return dollars_per_hour
    if gpu is None:
        return None
    host = hardware.match_host(gpu, registry)
    if host is not None and host.dollars_per_hour is not None:
        return float(host.dollars_per_hour)
    return None


def _host_block(gpu: hardware.GpuInfo | None) -> dict[str, Any]:
    if gpu is None:
        return {
            "detected": "no CUDA GPU",
            "compute_capability": "0.0",
            "supports_fp8": False,
            "supports_nvfp4": False,
        }
    return {
        "detected": gpu.name,
        "compute_capability": gpu.cc_str,
        "supports_fp8": gpu.supports_fp8,
        "supports_nvfp4": gpu.supports_nvfp4,
    }


def _provenance(
    model: ModelSpec, recipe: RecipeSpec, profile: bench.BenchmarkProfile, sample_seed: int
) -> dict[str, Any]:
    """What is needed to repeat the run that produced a card."""

    return {
        "git_sha": os.environ.get("QGATE_GIT_SHA", "unknown"),
        "hf_id": model.hf_id,
        "calibration_samples": recipe.calibration.num_samples,
        "benchmark": asdict(profile),
        "sample_seed": sample_seed,
    }


def _try_benchmark(
    checkpoint: str,
    profile: bench.BenchmarkProfile | None,
    tensor_parallel_size: int,
) -> tuple[bench.BenchmarkResult | None, str | None]:
    """Benchmark a checkpoint, returning the failure instead of raising it.

    A crashed benchmark must not throw away an evaluation that already succeeded. The
    missing efficiency figures still block the candidate.
    """

    try:
        result = run_isolated(
            bench.run_benchmark,
            checkpoint,
            profile=profile,
            tensor_parallel_size=tensor_parallel_size,
        )
    except StageError as error:
        print(error)
        return None, _reason(error)
    return result, None


def _reason(error: StageError) -> str:
    lines = str(error).strip().splitlines()
    return f"{lines[0].rstrip(':')}: {lines[-1]}" if len(lines) > 1 else lines[0]


def _consistency_warnings(card: dict[str, Any]) -> list[str]:
    """Check the paired evidence against the scores it is printed beside.

    Both come from the same run by different routes, so a disagreement means answers were
    read wrongly from the eval records.
    """

    warnings = []
    for task in card["accuracy"]["tasks"]:
        paired = task.get("paired")
        if not paired:
            continue
        n_docs, delta = task.get("n_docs"), task["delta"]
        if n_docs is not None and paired["n"] != n_docs:
            warnings.append(f"{task['task']}: paired {paired['n']} of {n_docs} documents")
        if delta is not None and abs(paired["drop"] - delta) > 0.05:
            warnings.append(
                f"{task['task']}: paired drop {paired['drop']:.2f} differs from {delta:.2f}"
            )
    return warnings


def _vram(result: bench.BenchmarkResult) -> float | None:
    """Device memory, only when the device reported it.

    The torch fallback misses vLLM's KV cache and worker allocations, so it is not a
    measurement of peak VRAM.
    """

    return result.peak_vram_gb if result.vram_source == "nvidia-smi" else None


def _supported(recipe: RecipeSpec, gpu: hardware.GpuInfo | None) -> bool:
    return hardware.recipe_supported(
        recipe.requires_blackwell, gpu, requires_fp8=recipe.scheme.startswith("FP8")
    )


def _failed_card(
    model: ModelSpec,
    recipe: RecipeSpec,
    registry: Registry,
    gpu: hardware.GpuInfo | None,
    limit_override: int | None,
    error: StageError,
) -> dict[str, Any]:
    """A BLOCK card for a candidate that could not be run: nothing ships unmeasured."""

    reason = _reason(error)
    gate = GateResult(
        verdict=BLOCK,
        binding_constraint=reason,
        accuracy_pass=False,
        throughput_pass=False,
        vram_pass=False,
        failures=[reason],
    )
    return build_scorecard(
        CandidateInputs(
            candidate=recipe.name,
            model=model.key,
            suite=registry.suite,
            eval_limit=limit_override,
            gate=gate,
            accuracy={},
            stack=resolved_stack(),
            host=_host_block(gpu),
        )
    )


def measure_baseline(
    model: ModelSpec,
    registry: Registry,
    limit_override: int | None,
    gpu: hardware.GpuInfo | None,
    dollars_per_hour: float | None,
    profile: bench.BenchmarkProfile | None = None,
    tensor_parallel_size: int = 1,
    noise_floor: bool = False,
) -> BaselineMeasurements:
    """Evaluate and benchmark the full-precision baseline once."""

    scores = run_isolated(
        evaluate_checkpoint,
        model.hf_id,
        registry.suite,
        limit_override=limit_override,
        tensor_parallel_size=tensor_parallel_size,
    )
    noise: dict[str, float] | None = None
    if noise_floor:
        again = run_isolated(
            evaluate_checkpoint,
            model.hf_id,
            registry.suite,
            limit_override=limit_override,
            tensor_parallel_size=tensor_parallel_size,
        )
        noise = {}
        for task_id, outcomes in scores.outcomes.items():
            comparison = compare(outcomes, again.outcomes.get(task_id, {}))
            if comparison is not None:
                noise[task_id] = comparison.flip_rate
    tok_s: float | None = None
    vram: float | None = None
    cost: float | None = None
    error: str | None = None
    if gpu is not None:
        result, error = _try_benchmark(model.hf_id, profile, tensor_parallel_size)
        if result is not None:
            tok_s = result.tokens_per_second
            vram = _vram(result)
            rate = _host_rate(registry, gpu, dollars_per_hour)
            if rate is not None and tok_s:
                cost = dollars_per_million_tokens(rate, tok_s)
    return BaselineMeasurements(
        scores=scores, tok_s=tok_s, vram_gb=vram, cost=cost, error=error, noise=noise
    )


def run_candidate(
    model: ModelSpec,
    recipe: RecipeSpec,
    registry: Registry,
    baseline: BaselineMeasurements,
    gpu: hardware.GpuInfo | None,
    limit_override: int | None,
    dollars_per_hour: float | None,
    work_dir: str | Path | None = None,
    profile: bench.BenchmarkProfile | None = None,
    tensor_parallel_size: int = 1,
    on_outcomes: Callable[[str, dict], None] | None = None,
) -> dict[str, Any]:
    """Run one recipe end to end and return its scorecard dict."""

    stack = resolved_stack()
    host_block = _host_block(gpu)
    supported = _supported(recipe, gpu)

    # Unsupported: report without a run. No quantize, no measurement, no false failure.
    if not supported:
        gate_result = evaluate_gate(
            deltas=[],
            throughput_ratio=None,
            vram_ratio=None,
            suite=registry.suite,
            policy=registry.gate,
            supported=False,
        )
        inp = CandidateInputs(
            candidate=recipe.name,
            model=model.key,
            suite=registry.suite,
            eval_limit=limit_override,
            gate=gate_result,
            accuracy={},
            supported=False,
            stack=stack,
            host=host_block,
        )
        return build_scorecard(inp)

    # Supported: quantize, evaluate, benchmark, cost, gate.
    tmp = work_dir or tempfile.mkdtemp(prefix=f"qgate-{recipe.name}-")
    ckpt_dir = Path(tmp) / f"{model.key}-{recipe.name}"
    run_isolated(quantize_model, model.hf_id, recipe, ckpt_dir)

    quant_scores = run_isolated(
        evaluate_checkpoint,
        str(ckpt_dir),
        registry.suite,
        limit_override=limit_override,
        tensor_parallel_size=tensor_parallel_size,
    )

    if on_outcomes is not None:
        on_outcomes(recipe.name, quant_scores.outcomes)

    # Accuracy deltas and the per-task accuracy block for the report.
    accuracy: dict[str, tuple[float, float, str]] = {}
    deltas: list[TaskDelta] = []
    paired: dict[str, dict] = {}
    for task in registry.suite.tasks:
        if task.id not in baseline.scores.scores or task.id not in quant_scores.scores:
            continue
        b = baseline.scores.scores[task.id]
        q = quant_scores.scores[task.id]
        metric_key = quant_scores.metrics.get(task.id, task.metric)
        accuracy[task.id] = (b, q, metric_key)
        deltas.append(TaskDelta(task_id=task.id, baseline=b, quant=q))
        comparison = compare(
            baseline.scores.outcomes.get(task.id, {}), quant_scores.outcomes.get(task.id, {})
        )
        if comparison is not None:
            paired[task.id] = comparison.as_dict()

    # Benchmark the quantized checkpoint.
    quant_tok_s: float | None = None
    quant_vram: float | None = None
    quant_cost: float | None = None
    throughput_ratio: float | None = None
    vram_ratio: float | None = None
    bench_error: str | None = None
    if gpu is not None:
        result, bench_error = _try_benchmark(str(ckpt_dir), profile, tensor_parallel_size)
        if result is not None:
            quant_tok_s = result.tokens_per_second
            quant_vram = _vram(result)
            if baseline.tok_s:
                throughput_ratio = quant_tok_s / baseline.tok_s
            if quant_vram:
                vram_ratio = (baseline.vram_gb / quant_vram) if baseline.vram_gb else None
            rate = _host_rate(registry, gpu, dollars_per_hour)
            if rate is not None and quant_tok_s:
                quant_cost = dollars_per_million_tokens(rate, quant_tok_s)

    gate_result = evaluate_gate(
        deltas=deltas,
        throughput_ratio=throughput_ratio,
        vram_ratio=vram_ratio,
        suite=registry.suite,
        policy=registry.gate,
        supported=True,
    )
    for label, error in (("baseline", baseline.error), ("candidate", bench_error)):
        if error:
            gate_result.failures.append(f"{label} {error}")

    inp = CandidateInputs(
        candidate=recipe.name,
        model=model.key,
        suite=registry.suite,
        eval_limit=limit_override,
        gate=gate_result,
        accuracy=accuracy,
        paired=paired,
        n_docs=quant_scores.n_docs,
        noise=baseline.noise,
        baseline_tok_s=baseline.tok_s,
        quant_tok_s=quant_tok_s,
        baseline_vram_gb=baseline.vram_gb,
        quant_vram_gb=quant_vram,
        baseline_cost=baseline.cost,
        quant_cost=quant_cost,
        supported=True,
        stack=stack,
        host=host_block,
    )
    card = build_scorecard(inp)
    card["warnings"] = _consistency_warnings(card)
    return card


def run_gate(
    model_key: str,
    recipe_names: list[str],
    registry: Registry,
    limit_override: int | None = None,
    dollars_per_hour: float | None = None,
    work_dir: str | Path | None = None,
    profile: bench.BenchmarkProfile | None = None,
    tensor_parallel_size: int = 1,
    on_scorecard: Callable[[dict[str, Any]], None] | None = None,
    on_outcomes: Callable[[str, dict], None] | None = None,
    noise_floor: bool = False,
) -> list[dict[str, Any]]:
    """Run the full gate for one model across a list of recipes.

    Returns one scorecard dict per recipe, in the order given. ``on_scorecard`` is called
    as each one is ready, so a later crash cannot lose earlier results. A candidate whose
    stage fails gets a BLOCK card naming the failure.
    """

    model = registry.model(model_key)
    recipes = [registry.recipe(name) for name in recipe_names]
    gpu = hardware.detect_gpu()

    # With nothing runnable on this host there is no reason to load the baseline.
    if any(_supported(r, gpu) for r in recipes):
        baseline = measure_baseline(
            model,
            registry,
            limit_override,
            gpu,
            dollars_per_hour,
            profile=profile,
            tensor_parallel_size=tensor_parallel_size,
            noise_floor=noise_floor,
        )
        if on_outcomes is not None:
            on_outcomes("baseline", baseline.scores.outcomes)
    else:
        baseline = BaselineMeasurements(scores=EvalScores(), tok_s=None, vram_gb=None, cost=None)

    scorecards: list[dict[str, Any]] = []
    for recipe in recipes:
        try:
            card = run_candidate(
                model,
                recipe,
                registry,
                baseline,
                gpu,
                limit_override,
                dollars_per_hour,
                work_dir=work_dir,
                profile=profile,
                tensor_parallel_size=tensor_parallel_size,
                on_outcomes=on_outcomes,
            )
        except StageError as error:
            print(error)
            card = _failed_card(model, recipe, registry, gpu, limit_override, error)
        card["run"] = _provenance(
            model, recipe, profile or bench.BenchmarkProfile(), registry.suite.sample_seed
        )
        scorecards.append(card)
        if on_scorecard is not None:
            on_scorecard(card)
    return scorecards
