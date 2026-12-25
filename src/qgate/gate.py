"""The gate decision.

Given the per-task accuracy deltas and the efficiency ratios for one candidate, decide
SHIP or BLOCK against the policy in ``configs/gate.yaml``. The decision is a pure
function of its inputs, so the tests in ``tests/test_gate.py`` exercise it on synthetic
scorecards with no GPU.

The rule, from FACTS.md section 6:

* Accuracy gate: block if the drop versus the full-precision baseline exceeds the
  threshold on any gated task. Overall-average drop <= 1.0 point; each reasoning task
  drop <= 1.0 point; each general task drop <= 2.0 points.
* Throughput gate: ship only if measured tokens/sec improve by >= 1.3x.
* VRAM gate: ship only if measured peak VRAM drops by >= 1.3x.
* Decision: SHIP only if the accuracy gate passes and both efficiency gates pass;
  otherwise BLOCK, naming the failing task and the measured drop.

Missing or non-finite evidence is a BLOCK: the gate never ships what it did not measure.

A candidate whose format is unsupported on the detected GPU is reported as UNSUPPORTED,
not BLOCK, so a student without a Blackwell GPU is not told that NVFP4 failed.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .registry import EvalSuite, GatePolicy

SHIP = "SHIP"
BLOCK = "BLOCK"
UNSUPPORTED = "UNSUPPORTED"


@dataclass
class TaskDelta:
    """One task's baseline and quant scores, in percentage points (0 to 100)."""

    task_id: str
    baseline: float
    quant: float

    @property
    def drop(self) -> float:
        """Baseline minus quant. Positive means the quant is worse."""
        return self.baseline - self.quant


@dataclass
class GateResult:
    """The verdict for one candidate."""

    verdict: str  # SHIP | BLOCK | UNSUPPORTED
    binding_constraint: str  # short reason for the verdict
    accuracy_pass: bool
    throughput_pass: bool
    vram_pass: bool
    failures: list[str] = field(default_factory=list)
    average_drop: float | None = None

    @property
    def shipped(self) -> bool:
        return self.verdict == SHIP


def _score_problem(d: TaskDelta) -> str | None:
    """Say why a score pair cannot be evidence, or return ``None`` if it can."""

    if not (math.isfinite(d.baseline) and math.isfinite(d.quant)):
        return "score is not a finite number"
    if not (0.0 <= d.baseline <= 100.0 and 0.0 <= d.quant <= 100.0):
        return "score is outside 0 to 100"
    if d.baseline == 0.0:
        return "baseline scored zero, so the eval is broken"
    return None


def _check_accuracy(
    deltas: list[TaskDelta],
    suite: EvalSuite,
    policy: GatePolicy,
) -> tuple[bool, list[str], float | None]:
    """Return (pass, failure messages, average drop)."""

    failures: list[str] = []

    # Every task in the suite must have a score: an absent task is absent evidence.
    scored = {d.task_id for d in deltas}
    for t in suite.tasks:
        if t.id not in scored:
            failures.append(f"{t.id} ({t.task_class}) not evaluated")

    # A repeated task would be counted twice in the average.
    counts = Counter(d.task_id for d in deltas)
    failures += [f"{task_id} scored more than once" for task_id, n in counts.items() if n > 1]

    usable: list[TaskDelta] = []
    for d in deltas:
        problem = _score_problem(d)
        if problem is None:
            usable.append(d)
        else:
            failures.append(f"{d.task_id} {problem} (baseline {d.baseline} -> quant {d.quant})")

    average_drop = sum(d.drop for d in usable) / len(usable) if usable else None

    if average_drop is not None and average_drop > policy.overall_average_drop_max:
        failures.append(
            f"overall average drop {average_drop:.2f} pt > {policy.overall_average_drop_max:.2f} pt"
        )

    for d in usable:
        task = suite.task(d.task_id)
        limit = (
            policy.reasoning_task_drop_max if task.is_reasoning else policy.general_task_drop_max
        )
        if d.drop > limit:
            kind = "reasoning" if task.is_reasoning else "general"
            failures.append(
                f"{d.task_id} ({kind}) drop {d.drop:.2f} pt > {limit:.2f} pt "
                f"(baseline {d.baseline:.2f} -> quant {d.quant:.2f})"
            )

    return (len(failures) == 0), failures, average_drop


def _check_ratio(name: str, ratio: float | None, minimum: float) -> tuple[bool, str | None]:
    """Return (pass, failure message) for one efficiency ratio."""

    if ratio is None:
        return False, f"{name} not measured"
    if not math.isfinite(ratio) or ratio <= 0:
        return False, f"{name} ratio is not a positive finite number ({ratio})"
    if ratio < minimum:
        return False, f"{name} ratio {ratio:.2f}x < {minimum:.2f}x"
    return True, None


def evaluate_gate(
    deltas: list[TaskDelta],
    throughput_ratio: float | None,
    vram_ratio: float | None,
    suite: EvalSuite,
    policy: GatePolicy,
    supported: bool = True,
) -> GateResult:
    """Decide SHIP / BLOCK / UNSUPPORTED for one candidate.

    Parameters
    ----------
    deltas:
        One :class:`TaskDelta` per gated task.
    throughput_ratio:
        quant tokens/sec divided by baseline tokens/sec. ``None`` if not measured.
    vram_ratio:
        baseline peak VRAM divided by quant peak VRAM. ``None`` if not measured.
    suite:
        The evaluation suite, used to classify each task as reasoning or general.
    policy:
        The gate thresholds.
    supported:
        ``False`` when the candidate's format is not supported on the detected GPU
        (for example NVFP4 on a non-Blackwell host). The verdict is then UNSUPPORTED.
    """

    if not supported:
        return GateResult(
            verdict=UNSUPPORTED,
            binding_constraint="format not supported on the detected GPU",
            accuracy_pass=False,
            throughput_pass=False,
            vram_pass=False,
            failures=["format unsupported on this host; measure on a supported GPU"],
        )

    accuracy_pass, acc_failures, average_drop = _check_accuracy(deltas, suite, policy)

    failures = list(acc_failures)
    throughput_pass, message = _check_ratio(
        "throughput", throughput_ratio, policy.min_throughput_ratio
    )
    failures += [message] if message else []
    vram_pass, message = _check_ratio("VRAM", vram_ratio, policy.min_vram_ratio)
    failures += [message] if message else []

    ship = accuracy_pass and throughput_pass and vram_pass
    if ship:
        verdict = SHIP
        binding = "all gates passed"
    else:
        verdict = BLOCK
        binding = failures[0] if failures else "unknown"

    return GateResult(
        verdict=verdict,
        binding_constraint=binding,
        accuracy_pass=accuracy_pass,
        throughput_pass=throughput_pass,
        vram_pass=vram_pass,
        failures=failures,
        average_drop=average_drop,
    )
