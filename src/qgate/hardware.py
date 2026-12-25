"""GPU detection and format support.

The harness needs to know two things about the machine it runs on: which GPU it is (to
print the FLOPs and HBM row from ``configs/hosts.yaml``), and which low-precision formats
that GPU can run. FP8 Tensor Core math needs compute capability 8.9 or higher (Ada,
Hopper, Blackwell). NVFP4 kernels need Blackwell, compute capability 10.0 or higher.

``torch`` is imported lazily so that importing this module does not require CUDA. When
torch or a GPU is absent, :func:`detect_gpu` returns ``None`` and the caller decides what
to do (the smoke path runs the gate logic on synthetic data without a GPU).
"""

from __future__ import annotations

from dataclasses import dataclass

from .registry import HostSpec, Registry

# Minimum compute capability for each format, as (major, minor) tuples.
FP8_MIN_CC = (8, 9)
NVFP4_MIN_CC = (10, 0)


@dataclass(frozen=True)
class GpuInfo:
    """What we detected about the current GPU."""

    name: str
    compute_capability: tuple[int, int]
    total_memory_gb: float
    device_count: int

    @property
    def cc_str(self) -> str:
        return f"{self.compute_capability[0]}.{self.compute_capability[1]}"

    @property
    def supports_fp8(self) -> bool:
        return self.compute_capability >= FP8_MIN_CC

    @property
    def supports_nvfp4(self) -> bool:
        # NVFP4 hardware kernels are Blackwell (sm_100) and newer.
        return self.compute_capability[0] >= NVFP4_MIN_CC[0]


def detect_gpu() -> GpuInfo | None:
    """Return :class:`GpuInfo` for GPU 0, or ``None`` if no CUDA GPU is available."""

    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None

    major, minor = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    return GpuInfo(
        name=torch.cuda.get_device_name(0),
        compute_capability=(major, minor),
        total_memory_gb=props.total_memory / (1024**3),
        device_count=torch.cuda.device_count(),
    )


def recipe_supported(
    requires_blackwell: bool, gpu: GpuInfo | None, requires_fp8: bool = False
) -> bool:
    """Return whether a recipe can run on this GPU.

    A Blackwell-only recipe (NVFP4) is unsupported on a non-Blackwell GPU, and unsupported
    when no GPU is detected. An FP8 recipe needs compute capability 8.9. Any other recipe
    is supported whenever a GPU is present.
    """

    if gpu is None:
        return False
    if requires_blackwell:
        return gpu.supports_nvfp4
    if requires_fp8:
        return gpu.supports_fp8
    return True


def match_host(gpu: GpuInfo, registry: Registry) -> HostSpec | None:
    """Best-effort match of the detected GPU to a row in ``configs/hosts.yaml``.

    A host matches when its ``gpu_name_match`` string appears in the GPU name, ignoring
    case, spaces and hyphens (for example "H100" in "NVIDIA H100 80GB HBM3"). Hosts
    without that field, such as the multi-GPU DGX aggregate, are never auto-matched.
    Returns ``None`` if nothing matches, in which case the report prints the detected name
    and leaves the datasheet row blank rather than guessing.
    """

    def squash(text: str) -> str:
        return text.lower().replace(" ", "").replace("-", "")

    name = squash(gpu.name)
    for host in registry.hosts.values():
        token = host.raw.get("gpu_name_match")
        if token and squash(str(token)) in name:
            return host
    return None


def describe(gpu: GpuInfo | None, registry: Registry) -> str:
    """A one-line human summary of the GPU and its format support."""

    if gpu is None:
        return "no CUDA GPU detected (config and gate logic still run; no measurements)"
    host = match_host(gpu, registry)
    hbm = (
        f"{host.hbm_gb:.0f} GB {host.raw.get('hbm_type', '')}".strip()
        if host
        else (f"{gpu.total_memory_gb:.0f} GB")
    )
    formats = []
    if gpu.supports_fp8:
        formats.append("FP8")
    if gpu.supports_nvfp4:
        formats.append("NVFP4")
    fmt = ", ".join(formats) if formats else "no low-precision Tensor Core formats"
    return f"{gpu.name} (cc {gpu.cc_str}, {hbm}, x{gpu.device_count}); supports: {fmt}"
