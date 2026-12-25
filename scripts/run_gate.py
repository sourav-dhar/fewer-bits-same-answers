#!/usr/bin/env python3
"""Run the full gate from a checkout. The CLI itself lives in ``qgate.cli``."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qgate.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
