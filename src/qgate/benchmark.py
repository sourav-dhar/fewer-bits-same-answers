"""Throughput and peak VRAM measurement under vLLM.

The benchmark drives a served checkpoint at a fixed request profile (a set number of
prompts, a fixed input length, a fixed output length) and measures the output tokens per
second and the peak device memory. ``ignore_eos=True`` forces every request to generate
the full output length, so the token count is exact and does not depend on when the model
would have stopped.

vLLM is imported inside the function so that importing this module, and the config tests
around it, do not require a GPU or the vLLM install.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

from .telemetry import PeakVRAMSampler, VRAMReading


@dataclass
class BenchmarkProfile:
    """The fixed request shape for a throughput measurement."""

    num_prompts: int = 64
    input_len: int = 512
    output_len: int = 256
    warmup_prompts: int = 8
    seed: int = 0
    # The KV cache is pinned to the same size for baseline and candidate, so the
    # difference in device memory comes from the model, not from vLLM's preallocation.
    kv_cache_gb: float | None = 4.0
    # The timed run is repeated and the median rate is reported.
    repeats: int = 3

    def total_output_tokens(self) -> int:
        return self.num_prompts * self.output_len


@dataclass
class BenchmarkResult:
    """Everything one benchmark run produced."""

    tokens_per_second: float
    total_output_tokens: int
    wall_seconds: float
    peak_vram_gb: float
    vram_source: str
    profile: BenchmarkProfile
    engine: str = "vllm"


def _synthetic_prompts(profile: BenchmarkProfile, tokenizer) -> list[dict]:
    """Build prompts of exactly ``input_len`` tokens from a seeded walk of the vocabulary.

    Token ids are passed to the engine directly. Decoding them to text and letting the
    engine tokenize again changes the length (about 540 tokens for a requested 512), which
    pushes requests over ``max_model_len`` and silently cuts their output short.
    """

    import random

    rng = random.Random(profile.seed)
    vocab_size = getattr(tokenizer, "vocab_size", 32000)
    # Avoid special-token ids at the very bottom of the vocabulary.
    low = min(1000, vocab_size // 4)
    return [
        {"prompt_token_ids": [rng.randrange(low, vocab_size) for _ in range(profile.input_len)]}
        for _ in range(profile.num_prompts)
    ]


def engine_kwargs(
    checkpoint: str,
    profile: BenchmarkProfile,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    quantization: str | None = None,
) -> dict:
    """Build the vLLM engine arguments for one benchmark run."""

    kwargs = dict(
        model=checkpoint,
        tensor_parallel_size=tensor_parallel_size,
        # Ignored by vLLM once kv_cache_memory_bytes is set.
        gpu_memory_utilization=gpu_memory_utilization,
        # Warm-up prompts are reused in the timed run; a cache hit would inflate tok/s.
        enable_prefix_caching=False,
        max_model_len=max_model_len,
        quantization=quantization,
        seed=profile.seed,
    )
    if profile.kv_cache_gb:
        kwargs["kv_cache_memory_bytes"] = int(profile.kv_cache_gb * 1024**3)
    return kwargs


def run_benchmark(
    checkpoint: str,
    profile: BenchmarkProfile | None = None,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9,
    max_model_len: int | None = None,
    device_index: int = 0,
    quantization: str | None = None,
) -> BenchmarkResult:
    """Measure output tokens/sec and peak VRAM for ``checkpoint`` under vLLM.

    Parameters
    ----------
    checkpoint:
        A Hugging Face id or a local path to a compressed-tensors checkpoint.
    profile:
        The request profile. Defaults to :class:`BenchmarkProfile`.
    tensor_parallel_size:
        Number of GPUs for tensor parallelism.
    gpu_memory_utilization:
        Fraction of VRAM vLLM may use for weights and KV cache.
    max_model_len:
        Cap on sequence length; defaults to ``input_len + output_len`` rounded up.
    quantization:
        vLLM quantization backend hint. ``None`` lets vLLM read it from the checkpoint's
        ``compressed-tensors`` config, which is the usual path.
    """

    from vllm import LLM, SamplingParams

    profile = profile or BenchmarkProfile()
    if max_model_len is None:
        max_model_len = profile.input_len + profile.output_len + 16

    llm = LLM(
        **engine_kwargs(
            checkpoint,
            profile,
            tensor_parallel_size,
            gpu_memory_utilization,
            max_model_len,
            quantization,
        )
    )
    tokenizer = llm.get_tokenizer()
    prompts = _synthetic_prompts(profile, tokenizer)

    sampling = SamplingParams(
        max_tokens=profile.output_len,
        min_tokens=profile.output_len,
        ignore_eos=True,
        temperature=0.0,
    )

    # Warm up so the first-run compilation and cache allocation do not skew the timing.
    if profile.warmup_prompts > 0:
        llm.generate(prompts[: profile.warmup_prompts], sampling, use_tqdm=False)

    rates: list[float] = []
    total_out, wall = 0, 0.0
    with PeakVRAMSampler(device_index=device_index) as sampler:
        for _ in range(max(1, profile.repeats)):
            start = time.perf_counter()
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            elapsed = time.perf_counter() - start
            produced = sum(len(o.outputs[0].token_ids) for o in outputs)
            expected = len(prompts) * profile.output_len
            if produced != expected:
                raise RuntimeError(
                    f"engine produced {produced} tokens, expected {expected}: "
                    "the request profile was not honoured"
                )
            rates.append(produced / elapsed if elapsed > 0 else 0.0)
            total_out += produced
            wall += elapsed

    tok_s = statistics.median(rates)
    reading: VRAMReading = sampler.reading

    return BenchmarkResult(
        tokens_per_second=tok_s,
        total_output_tokens=total_out,
        wall_seconds=wall,
        peak_vram_gb=reading.peak_gb,
        vram_source=reading.source,
        profile=profile,
    )
