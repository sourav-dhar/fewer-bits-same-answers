"""Run one pipeline stage in its own process.

vLLM does not hand GPU memory back reliably inside a live process, so a stage that runs
after another one in the same process measures the leftovers as well. Each stage (quantize,
evaluate, benchmark) therefore runs in a fresh interpreter that leads its own process
group. When the stage returns, the whole group is killed, which also removes any engine
worker it left behind.
"""

from __future__ import annotations

import os
import pickle
import signal
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .telemetry import device_memory_mib, wait_for_release


class StageError(RuntimeError):
    """A pipeline stage failed in its child process."""


def run_isolated(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call ``func(*args, **kwargs)`` in a fresh process and return its result.

    ``func`` must be importable by name, and arguments and result must be picklable.

    Raises
    ------
    StageError
        If the stage raised, or the process died without returning a result.
    """

    with tempfile.TemporaryDirectory(prefix="qgate-stage-") as tmp:
        request, response = Path(tmp) / "request", Path(tmp) / "response"
        request.write_bytes(pickle.dumps((func, args, kwargs)))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        # stdout and stderr are inherited, so the stage's own logs stay visible.
        before = device_memory_mib()
        proc = subprocess.Popen(
            [sys.executable, "-m", "qgate.isolate", str(request), str(response)],
            env=env,
            start_new_session=True,
        )
        try:
            code = proc.wait()
        finally:
            _kill_group(proc.pid)
            # A killed engine releases device memory a moment after the signal. Starting
            # the next stage earlier would put the leftovers into its measurement.
            if before is not None and not wait_for_release(before):
                print(f"warning: device memory not released, was {before:.0f} MiB before")
        name = getattr(func, "__name__", repr(func))
        if not response.exists():
            raise StageError(f"{name} exited with code {code} without a result")
        ok, payload = pickle.loads(response.read_bytes())
        if not ok:
            raise StageError(f"{name} failed:\n{payload}")
        return payload


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _child(request: str, response: str) -> int:
    try:
        func, args, kwargs = pickle.loads(Path(request).read_bytes())
        outcome: tuple[bool, Any] = (True, func(*args, **kwargs))
    except BaseException:
        outcome = (False, traceback.format_exc())
    Path(response).write_bytes(pickle.dumps(outcome))
    return 0 if outcome[0] else 1


if __name__ == "__main__":
    code = _child(sys.argv[1], sys.argv[2])
    # Skip interpreter teardown: engine threads can hang it, and the parent kills the group.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
