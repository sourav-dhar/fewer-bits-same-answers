#!/usr/bin/env python3
"""Recover the result files a GPU job printed into its log.

hf jobs logs <job-id> > job.log
python scripts/collect_job.py job.log --out results/measured
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import re
import sys
from pathlib import Path

START = re.compile(r"<<<QGATE_FILE ([A-Za-z0-9._-]+)>>>\s*$")
END = "<<<QGATE_END>>>"


def extract(log: str) -> dict[str, bytes]:
    """Return ``{file name: content}``; a later complete copy replaces an earlier one."""

    files: dict[str, bytes] = {}
    name: str | None = None
    chunks: list[str] = []
    for line in log.splitlines():
        match = START.search(line)
        if match:
            name, chunks = match.group(1), []
        elif END in line and name:
            try:
                data = base64.b64decode("".join(chunks), validate=True)
                if name.endswith(".json"):
                    json.loads(data)
                files[name] = data
            except (binascii.Error, ValueError):
                print(f"skipped a damaged copy of {name}", file=sys.stderr)
            name = None
        elif name:
            chunks.append(line.strip())
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/measured"))
    args = parser.parse_args(argv)

    files = extract(args.log.read_text(errors="replace"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in sorted(files.items()):
        (args.out / Path(name).name).write_bytes(data)
        print(f"wrote {args.out / name}")
    return 0 if files else 1


if __name__ == "__main__":
    raise SystemExit(main())
