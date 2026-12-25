"""Waiting for a killed stage to give its device memory back."""

from __future__ import annotations

from qgate import telemetry


def _readings(monkeypatch, values):
    it = iter(values)
    monkeypatch.setattr(telemetry, "_query_nvidia_smi", lambda index: next(it))
    monkeypatch.setattr(telemetry.time, "sleep", lambda seconds: None)


def test_returns_once_memory_is_back(monkeypatch):
    _readings(monkeypatch, [90000, 40000, 900])
    assert telemetry.wait_for_release(before_mib=500)


def test_gives_up_after_the_timeout(monkeypatch):
    _readings(monkeypatch, [90000] * 3)
    assert not telemetry.wait_for_release(before_mib=500, timeout_s=0)


def test_without_nvidia_smi_there_is_nothing_to_wait_for(monkeypatch):
    _readings(monkeypatch, [None])
    assert telemetry.wait_for_release(before_mib=500)
