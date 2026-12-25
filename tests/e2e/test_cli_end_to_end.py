"""The real CLI, run as a user would run it, against the fake GPU stack.

Everything between the command line and the files on disk is the production code: config
loading, process isolation, the stage functions, the VRAM sampler, the gate, the scorecard
schema and the report renderers.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from qgate.report import validate_scorecard

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX process groups")

SHIPS = {"accuracy": 0.80, "speed": 2.0, "vram_mib": 12000}
LOSES_ACCURACY = {"accuracy": 0.70, "speed": 2.0, "vram_mib": 9000}


@pytest.fixture
def gate(repo_root, tmp_path):
    """Run ``scripts/run_gate.py`` and return ``(completed process, cards by recipe)``."""

    fake = repo_root / "tests" / "e2e" / "fake_gpu"

    def run(recipes, scenario, **env):
        results = tmp_path / "results"
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(fake), str(repo_root / "src")]),
            "PATH": os.pathsep.join([str(fake / "bin"), os.environ["PATH"]]),
            "QGATE_FAKE_SCENARIO": json.dumps(scenario),
            "QGATE_FAKE_VRAM_FILE": str(tmp_path / "vram"),
            "QGATE_GIT_SHA": "e2e",
            **env,
        }
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_gate.py",
                "--model", "qwen2.5-7b-instruct",
                "--recipes", recipes,
                "--results", str(results),
                "--work-dir", str(tmp_path / "work"),
                "--dollars-per-hour", "2.75",
                "--bench-prompts", "4",
                "--noise-floor",
            ],
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )  # fmt: skip
        cards = {}
        for path in results.glob("*.json"):
            card = json.loads(path.read_text())
            cards[card["candidate"]] = card
        return proc, cards

    return run


def test_one_candidate_ships_and_one_is_blocked(gate, schema_path):
    proc, cards = gate(
        "fp8_w8a8,int4_awq_w4a16", {"fp8_w8a8": SHIPS, "int4_awq_w4a16": LOSES_ACCURACY}
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr  # one BLOCK
    assert cards["fp8_w8a8"]["verdict"]["decision"] == "SHIP"
    assert cards["int4_awq_w4a16"]["verdict"]["decision"] == "BLOCK"
    for card in cards.values():
        validate_scorecard(card, schema_path)


def test_scorecard_reports_what_the_fake_hardware_did(gate):
    _, cards = gate("fp8_w8a8", {"fp8_w8a8": SHIPS})
    card = cards["fp8_w8a8"]
    vram = card["efficiency"]["peak_vram_gb"]
    assert vram["baseline"] == {"value": 20000 / 1024, "kind": "measured"}
    assert vram["ratio"] == pytest.approx(20000 / 12000)
    assert card["efficiency"]["throughput_tok_s"]["ratio"] == pytest.approx(2.0, rel=0.35)
    assert card["accuracy"]["tasks"][0]["paired"]["flip_rate"] == 0.0
    assert card["run"]["git_sha"] == "e2e"
    assert card["host"]["compute_capability"] == "12.0"


def test_evidence_agrees_with_scores_for_every_record_shape(gate, tmp_path):
    _, cards = gate("int4_awq_w4a16", {"int4_awq_w4a16": LOSES_ACCURACY})
    card = cards["int4_awq_w4a16"]
    assert card["warnings"] == []
    tasks = {t["task"]: t for t in card["accuracy"]["tasks"]}
    for name in ("gsm8k", "mmlu", "arc_challenge", "truthfulqa_mc2"):
        assert tasks[name]["paired"]["flip_rate"] > 0
        assert tasks[name]["paired"]["worse"] > 0
        assert tasks[name]["noise_flip_rate"] == 0.0
    saved = sorted(p.name for p in (tmp_path / "results").glob("*.outcomes.json.gz"))
    assert saved == [
        "qwen2.5-7b-instruct-baseline.outcomes.json.gz",
        "qwen2.5-7b-instruct-int4_awq_w4a16.outcomes.json.gz",
    ]


def test_each_stage_releases_device_memory_before_the_next(gate):
    proc, _ = gate("fp8_w8a8", {"fp8_w8a8": SHIPS})
    assert "device memory not released" not in proc.stdout


def test_a_crashing_candidate_does_not_lose_the_others(gate):
    proc, cards = gate(
        "int4_gptq_w4a16,fp8_w8a8", {"int4_gptq_w4a16": {"crash": True}, "fp8_w8a8": SHIPS}
    )
    assert "out of memory" in cards["int4_gptq_w4a16"]["verdict"]["binding_constraint"]
    assert cards["fp8_w8a8"]["verdict"]["decision"] == "SHIP", proc.stdout + proc.stderr


def test_without_a_gpu_everything_is_unsupported_and_exit_is_clean(gate):
    proc, cards = gate("fp8_w8a8,nvfp4", {}, QGATE_FAKE_NO_GPU="1")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert {c["verdict"]["decision"] for c in cards.values()} == {"UNSUPPORTED"}
