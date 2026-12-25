"""Peak VRAM sampling during a benchmark.

vLLM manages its own CUDA memory (weights plus a pre-allocated KV cache), so
``torch.cuda.max_memory_allocated`` does not see the whole picture. The reliable
measurement is the device's reported memory use, polled from ``nvidia-smi`` on a
background thread while the benchmark runs. We keep the maximum.

``PeakVRAMSampler`` is a context manager::

    with PeakVRAMSampler(device_index=0) as sampler:
        run_the_benchmark()
    peak_gb = sampler.peak_gb

If ``nvidia-smi`` is not available, the sampler falls back to
``torch.cuda.max_memory_allocated`` and records that the reading is torch-only, which
undercounts the KV cache. The scorecard notes which source produced the number.
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass


@dataclass
class VRAMReading:
    """The result of a sampling window."""

    peak_gb: float
    source: str  # "nvidia-smi" | "torch" | "none"
    samples: int


def _query_nvidia_smi(device_index: int) -> float | None:
    """Return used memory in MiB for one device, or ``None`` if the query fails."""

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None
    line = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
    try:
        return float(line)
    except ValueError:
        return None


def device_memory_mib(device_index: int = 0) -> float | None:
    """Memory in use on one device right now, or ``None`` if it cannot be read."""

    return _query_nvidia_smi(device_index)


def wait_for_release(
    before_mib: float, device_index: int = 0, slack_mib: float = 512, timeout_s: float = 60
) -> bool:
    """Wait until device memory is back near ``before_mib``. Return whether it got there."""

    deadline = time.monotonic() + timeout_s
    while True:
        used = _query_nvidia_smi(device_index)
        if used is None or used <= before_mib + slack_mib:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


class PeakVRAMSampler:
    """Sample device memory on a background thread and keep the peak."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.1):
        self.device_index = device_index
        self.interval_s = interval_s
        self._peak_mib = 0.0
        self._samples = 0
        self._source = "none"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            used = _query_nvidia_smi(self.device_index)
            if used is not None:
                self._source = "nvidia-smi"
                self._peak_mib = max(self._peak_mib, used)
                self._samples += 1
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PeakVRAMSampler:
        try:
            import torch

            torch.cuda.reset_peak_memory_stats(self.device_index)
        except Exception:
            pass
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def reading(self) -> VRAMReading:
        """The peak reading. Falls back to torch if nvidia-smi never answered."""

        if self._samples > 0:
            return VRAMReading(
                peak_gb=self._peak_mib / 1024.0,
                source="nvidia-smi",
                samples=self._samples,
            )
        # Fallback: torch-only. Undercounts vLLM's KV cache; label it as such.
        try:
            import torch

            peak_bytes = torch.cuda.max_memory_allocated(self.device_index)
            return VRAMReading(
                peak_gb=peak_bytes / (1024**3),
                source="torch",
                samples=1,
            )
        except Exception:
            return VRAMReading(peak_gb=0.0, source="none", samples=0)

    @property
    def peak_gb(self) -> float:
        return self.reading.peak_gb
