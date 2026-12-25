"""Test setup: put the package on the path and expose the repo root and configs.

The tests import ``qgate`` without requiring an editable install, so a fresh checkout can
run ``pytest`` straight away. They exercise only the parts that do not need a GPU:
config loading, the gate decision, the cost arithmetic, and the scorecard schema.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def configs_dir(repo_root: Path) -> Path:
    return repo_root / "configs"


@pytest.fixture(scope="session")
def schema_path(repo_root: Path) -> Path:
    return repo_root / "results" / "scorecard.schema.json"


@pytest.fixture(scope="session")
def registry(configs_dir: Path):
    from qgate.registry import load_registry

    return load_registry(configs_dir)
