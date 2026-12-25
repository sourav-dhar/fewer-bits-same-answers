"""Every relative link and image in the Markdown points at a file that exists."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

PAGES = ["README.md", "CONTRIBUTING.md", "docs/REPRODUCE.md"]
if (Path(__file__).resolve().parents[2] / "docs" / "RESULTS.md").exists():
    PAGES.append("docs/RESULTS.md")
TARGET = re.compile(r'(?:\]\(|(?:src|href)=")([^)"#\s]+)')


@pytest.mark.parametrize("page", PAGES)
def test_relative_links_resolve(repo_root, page):
    path = repo_root / page
    links = [t for t in TARGET.findall(path.read_text()) if "://" not in t and ":" not in t]
    missing = [t for t in links if not (path.parent / t).exists()]
    assert missing == [], f"{page} links to files that do not exist"


def test_published_tables_match_the_scorecards(repo_root):
    proc = subprocess.run(
        [sys.executable, "docs/figures/results_md.py", "--check"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
