"""Gate logic on synthetic scorecards.

A small, uniform drop with strong efficiency ships. A hard-reasoning breach blocks even
when efficiency is strong. A weak throughput or VRAM ratio blocks even when accuracy is
fine. An unsupported format is reported as UNSUPPORTED, not BLOCK. None of this needs a GPU.
"""

from __future__ import annotations

from qgate.gate import BLOCK, SHIP, UNSUPPORTED, TaskDelta, evaluate_gate


def _uniform_deltas(registry, drop: float):
    return [TaskDelta(t.id, baseline=80.0, quant=80.0 - drop) for t in registry.suite.tasks]


def test_small_drop_strong_efficiency_ships(registry):
    deltas = _uniform_deltas(registry, drop=0.3)
    result = evaluate_gate(
        deltas,
        throughput_ratio=1.9,
        vram_ratio=2.0,
        suite=registry.suite,
        policy=registry.gate,
    )
    assert result.verdict == SHIP
    assert result.accuracy_pass and result.throughput_pass and result.vram_pass
    assert result.average_drop is not None
    assert abs(result.average_drop - 0.3) < 1e-9


def test_reasoning_breach_blocks(registry):
    reasoning = next(t for t in registry.suite.tasks if t.is_reasoning)
    deltas = []
    for t in registry.suite.tasks:
        if t.id == reasoning.id:
            deltas.append(TaskDelta(t.id, baseline=60.0, quant=45.0))  # 15-pt drop
        else:
            deltas.append(TaskDelta(t.id, baseline=80.0, quant=79.9))
    result = evaluate_gate(
        deltas,
        throughput_ratio=1.9,
        vram_ratio=2.0,
        suite=registry.suite,
        policy=registry.gate,
    )
    assert result.verdict == BLOCK
    assert not result.accuracy_pass
    assert any(reasoning.id in f for f in result.failures)


def test_general_task_uses_wider_threshold(registry):
    # A 1.5-pt drop on a general task passes (limit 2.0) but would fail a reasoning task.
    general = next(t for t in registry.suite.tasks if not t.is_reasoning)
    deltas = []
    for t in registry.suite.tasks:
        if t.id == general.id:
            deltas.append(TaskDelta(t.id, baseline=80.0, quant=78.5))  # 1.5-pt drop
        else:
            deltas.append(TaskDelta(t.id, baseline=80.0, quant=80.0))
    result = evaluate_gate(
        deltas,
        throughput_ratio=1.9,
        vram_ratio=2.0,
        suite=registry.suite,
        policy=registry.gate,
    )
    # Average drop is well under 1.0, and the single general drop is under its 2.0 limit.
    assert result.accuracy_pass
    assert result.verdict == SHIP


def test_weak_throughput_blocks(registry):
    deltas = _uniform_deltas(registry, drop=0.2)
    result = evaluate_gate(
        deltas,
        throughput_ratio=1.05,
        vram_ratio=2.0,
        suite=registry.suite,
        policy=registry.gate,
    )
    assert result.verdict == BLOCK
    assert result.accuracy_pass
    assert not result.throughput_pass
    assert any("throughput" in f for f in result.failures)


def test_weak_vram_blocks(registry):
    deltas = _uniform_deltas(registry, drop=0.2)
    result = evaluate_gate(
        deltas,
        throughput_ratio=1.9,
        vram_ratio=1.1,
        suite=registry.suite,
        policy=registry.gate,
    )
    assert result.verdict == BLOCK
    assert not result.vram_pass
    assert any("VRAM" in f for f in result.failures)


def test_average_drop_breach_blocks_even_if_each_task_ok(registry):
    # Every general task drops 1.5 (each under its 2.0 limit) but the average exceeds 1.0.
    deltas = []
    for t in registry.suite.tasks:
        drop = 1.5 if not t.is_reasoning else 0.9
        deltas.append(TaskDelta(t.id, baseline=80.0, quant=80.0 - drop))
    result = evaluate_gate(
        deltas,
        throughput_ratio=1.9,
        vram_ratio=2.0,
        suite=registry.suite,
        policy=registry.gate,
    )
    assert result.verdict == BLOCK
    assert any("average" in f for f in result.failures)


def test_unsupported_is_not_a_block(registry):
    result = evaluate_gate(
        deltas=[],
        throughput_ratio=None,
        vram_ratio=None,
        suite=registry.suite,
        policy=registry.gate,
        supported=False,
    )
    assert result.verdict == UNSUPPORTED
    assert result.verdict != BLOCK


def test_missing_efficiency_blocks(registry):
    # Accuracy fine, but nothing measured: the gate cannot ship what it did not measure.
    deltas = _uniform_deltas(registry, drop=0.2)
    result = evaluate_gate(
        deltas,
        throughput_ratio=None,
        vram_ratio=None,
        suite=registry.suite,
        policy=registry.gate,
    )
    assert result.verdict == BLOCK
    assert any("not measured" in f for f in result.failures)
