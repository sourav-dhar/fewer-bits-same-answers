"""qgate: a quantization pipeline with an accuracy gate.

The package takes a model, quantizes it with one recipe (FP8, INT4-AWQ, INT4-GPTQ, or
NVFP4), runs the same evaluation suite on the baseline and the quantized model, measures
throughput and peak VRAM under vLLM, computes a dollars-per-token figure, and ships the
quant only if the accuracy drop stays under threshold while the efficiency gains clear
their bars.

The one true sequence is: baseline eval before candidate eval; quantize before benchmark;
benchmark before gate; gate before report.

Every number the pipeline emits is tagged `measured`, `reference`, or `unsupported`, so a
reader never mistakes a published precedent for this run's result. The grounding rule is
stated in FACTS.md: we do not print a throughput, VRAM, latency, or accuracy number as if
we measured it unless it came out of the harness on a real run.
"""

from __future__ import annotations

__version__ = "0.9.0"

from .cost import dollars_per_million_tokens
from .gate import GateResult, evaluate_gate
from .registry import (
    EvalSuite,
    EvalTask,
    GatePolicy,
    HostSpec,
    ModelSpec,
    RecipeSpec,
    Registry,
    load_registry,
)

__all__ = [
    "__version__",
    "Registry",
    "ModelSpec",
    "RecipeSpec",
    "HostSpec",
    "GatePolicy",
    "EvalSuite",
    "EvalTask",
    "load_registry",
    "GateResult",
    "evaluate_gate",
    "dollars_per_million_tokens",
]
