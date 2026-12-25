"""The gate's rule on three made-up inputs, for the terminal demo. Not measurements."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qgate.gate import TaskDelta, evaluate_gate  # noqa: E402
from qgate.registry import load_registry  # noqa: E402

registry = load_registry()
COLOUR = {"SHIP": "\033[1;32m", "BLOCK": "\033[1;31m"}


def show(title: str, override: dict, speed: float = 1.9, memory: float = 1.6) -> None:
    deltas = [TaskDelta(t.id, 80.0, override.get(t.id, 79.7)) for t in registry.suite.tasks]
    result = evaluate_gate(deltas, speed, memory, registry.suite, registry.gate)
    print(f"\n  {title}")
    print(f"  {COLOUR[result.verdict]}{result.verdict:5}\033[0m  {result.binding_constraint}")


print("\033[1mOne rule, three made-up candidates\033[0m")
show("small drop, faster and lighter", {})
show("maths falls 12 points", {"gsm8k": 68.0})
show("one score came back as NaN", {"gsm8k": math.nan})
