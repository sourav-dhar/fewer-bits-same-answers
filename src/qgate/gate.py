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

A candidate whose format is unsupported on the detected GPU is reported as UNSUPPORTED,
not BLOCK, so a student without a Blackwell GPU is not told that NVFP4 failed.
"""

from __future__ import annotations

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


def _check_accuracy(
    deltas: list[TaskDelta],
    suite: EvalSuite,
    policy: GatePolicy,
) -> tuple[bool, list[str], float]:
    """Return (pass, failure messages, average drop)."""

    failures: list[str] = []
    drops = [d.drop for d in deltas]
    average_drop = sum(drops) / len(drops) if drops else 0.0

    if average_drop > policy.overall_average_drop_max:
        failures.append(
            f"overall average drop {average_drop:.2f} pt "
            f"> {policy.overall_average_drop_max:.2f} pt"
        )

    for d in deltas:
        task = suite.task(d.task_id)
        limit = (
            policy.reasoning_task_drop_max
            if task.is_reasoning
            else policy.general_task_drop_max
        )
        if d.drop > limit:
            kind = "reasoning" if task.is_reasoning else "general"
            failures.append(
                f"{d.task_id} ({kind}) drop {d.drop:.2f} pt > {limit:.2f} pt "
                f"(baseline {d.baseline:.2f} -> quant {d.quant:.2f})"
            )

    return (len(failures) == 0), failures, average_drop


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

    throughput_pass = (
        throughput_ratio is not None and throughput_ratio >= policy.min_throughput_ratio
    )
    vram_pass = vram_ratio is not None and vram_ratio >= policy.min_vram_ratio

    failures = list(acc_failures)
    if throughput_ratio is None:
        failures.append("throughput not measured")
    elif not throughput_pass:
        failures.append(
            f"throughput ratio {throughput_ratio:.2f}x "
            f"< {policy.min_throughput_ratio:.2f}x"
        )
    if vram_ratio is None:
        failures.append("VRAM not measured")
    elif not vram_pass:
        failures.append(
            f"VRAM ratio {vram_ratio:.2f}x < {policy.min_vram_ratio:.2f}x"
        )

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
