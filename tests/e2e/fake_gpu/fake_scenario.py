"""Shared state for the fake stack: what each recipe should look like."""

import json
import os
from pathlib import Path

BASELINE = {"accuracy": 0.80, "speed": 1.0, "vram_mib": 20000}


def profile(checkpoint: str) -> dict:
    """The behaviour of one checkpoint: the baseline, or the recipe that produced it."""

    marker = Path(checkpoint) / "fake_recipe.json"
    if not marker.exists():
        return BASELINE
    name = json.loads(marker.read_text())["recipe"]
    scenario = json.loads(os.environ.get("QGATE_FAKE_SCENARIO", "{}"))
    if scenario.get(name, {}).get("crash"):
        raise RuntimeError("CUDA out of memory (simulated)")
    return {**BASELINE, **scenario.get(name, {})}


def set_vram(mib: int) -> None:
    # Record the owner: like a real device, the memory is free once that process is gone.
    Path(os.environ["QGATE_FAKE_VRAM_FILE"]).write_text(f"{os.getpid()} {mib}")
