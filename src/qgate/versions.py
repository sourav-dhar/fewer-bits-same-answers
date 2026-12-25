"""Resolved stack versions for the scorecard header.

FACTS.md section 4 asks for version discipline: every scorecard records the resolved
versions of the stack that produced it, so a result is always traceable to the code that
made it. This module reads installed package versions with ``importlib.metadata`` and the
CUDA driver via torch when it is present. Nothing here needs a GPU; a missing package
resolves to ``"not installed"`` rather than raising.
"""

from __future__ import annotations

from importlib import metadata

# The packages the scorecard header pins, mapped to their distribution names.
STACK_PACKAGES = {
    "llmcompressor": "llmcompressor",
    "vllm": "vllm",
    "lm_eval": "lm_eval",
    "torch": "torch",
    "transformers": "transformers",
    "compressed_tensors": "compressed-tensors",
    "nvidia_modelopt": "nvidia-modelopt",
}


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "not installed"


def _cuda_driver() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.version.cuda or "unknown"
    except Exception:
        pass
    return "no cuda"


def resolved_stack() -> dict[str, str]:
    """Return a dict of resolved versions for the scorecard header."""

    out = {name: _version(dist) for name, dist in STACK_PACKAGES.items()}
    out["cuda_driver"] = _cuda_driver()
    return out
