# Quantization with an accuracy gate

## What you'll build

An automated quality gate for quantized models. You take one mid-size model, quantize it
four ways (FP8 W8A8, INT4 with AWQ, INT4 with GPTQ, and NVFP4 on Blackwell), and wrap each
candidate in a gate that scores it against the full-precision baseline on the same eval
suite, measures throughput and peak VRAM under vLLM, computes a dollars-per-token figure,
and returns `SHIP`, `BLOCK`, or `UNSUPPORTED`. The single graded artifact is the
**scorecard**: one JSON object per candidate with an `accuracy` block, an `efficiency`
block, and a verdict, where every numeric cell is labelled `measured`, `reference`, or
`unsupported`.

## How to finish this capstone

Produce a working pipeline and, for your chosen model, one scorecard per candidate. The
graded artifact is the scorecard JSON at `results/<model>__<recipe>.scorecard.json`, valid
against `results/scorecard.schema.json`. You are done when:

- `make test` and `make smoke` pass (a small drop ships, a reasoning breach blocks).
- The baseline is evaluated and benchmarked once, and reused for every candidate.
- All four recipes run to a `compressed-tensors` checkpoint on hardware that supports them.
- Each candidate has a scorecard with an accuracy block, an efficiency block, and a verdict
  measured against the thresholds in `configs/gate.yaml`.
- Every numeric cell carries a `kind`, and the JSON validates against the schema.
- The CI check runs the gate on a pull request and blocks a reasoning breach.

The honesty rule holds throughout: numbers you report as your result are ones you measured
with the harness, cited references carry their source URL, and nothing is fabricated.

## Overview

Take a model, quantize it four ways (FP8, INT4 with AWQ, INT4 with GPTQ, and NVFP4 on
Blackwell), and wrap each candidate in an automated quality gate. The gate runs the same
evaluation suite on the full-precision baseline and on the quantized model, measures
throughput and peak VRAM under vLLM, computes a dollars-per-token figure, and ships the
quant only if the accuracy drop stays under threshold while the efficiency gains clear
their bars. Nothing is declared a win without a run.

A quant is not free. It trades a little accuracy for memory and speed, and the loss can be
silent: a 4-bit weight-only quant can keep GSM8K nearly intact while it loses a hard
reasoning task. The gate is the thing that refuses to ship that regression.

## What the gate decides

For each candidate it produces one scorecard with three blocks and a verdict:

- **accuracy**: every gated task, baseline score, quant score, and the drop.
- **efficiency**: throughput (tokens/sec), peak VRAM, and dollars per million tokens, each
  as baseline, quant, and ratio.
- **verdict**: `SHIP`, `BLOCK`, or `UNSUPPORTED`, plus the constraint that decided it.

The decision rule, from `configs/gate.yaml`:

- **Accuracy gate**: block if the drop versus the baseline exceeds the threshold on any
  gated task. The defaults are: overall-average drop at most 1.0 point, each reasoning
  task at most 1.0 point, each general task at most 2.0 points.
- **Throughput gate**: ship only if measured tokens/sec improve by at least 1.3 times.
- **VRAM gate**: ship only if measured peak VRAM drops by at least 1.3 times.
- **Decision**: `SHIP` only if the accuracy gate passes and both efficiency gates pass;
  otherwise `BLOCK`, naming the failing task and its measured drop. A format the detected
  GPU cannot run (for example NVFP4 on a non-Blackwell host) is reported `UNSUPPORTED`,
  not `BLOCK`.

These thresholds are a policy choice, not a measurement. A student changes them for their
own risk tolerance.

## The two kinds of numbers

Every number in this repository is one of two kinds, and it is always labelled as one.

1. A **published reference**: a figure from a paper, a datasheet, or a model card, carried
   with its source. These describe other people's runs on their hardware. They set
   expectations. They are not this project's results.
2. A **measured value**: a number the harness produces on your GPU. This authoring
   environment has no production GPU, so the repository ships no throughput, VRAM, latency,
   or accuracy number as if it were measured here. Those cells read "run the harness," and
   the command that fills them sits beside the table.

Reference cells and measured cells never share a column without a label saying which is
which. The scorecard enforces this: every numeric cell carries a `kind` of `measured`,
`reference`, `unsupported`, or `not_measured`, and the JSON schema rejects a cell without
one. See `results/scorecard.schema.json`.

## Architecture

The pipeline runs one true sequence: baseline eval before candidate eval; quantize before
benchmark; benchmark before gate; gate before report.

```
                      configs/*.yaml  (models, recipes, eval suite, gate policy, hosts)
                              │  load_registry -> typed specs
                              ▼
  baseline model ──► evaluate.py (lm-eval on vLLM)  ─┐
                 └─► benchmark.py + telemetry.py     │  baseline scores, tok/s, peak VRAM
                                                     │
  each recipe ──► quantize.py (llm-compressor)       │
              └─► compressed-tensors checkpoint      │
                     │                               │
                     ├─► evaluate.py  ───────────────┤  quant scores
                     └─► benchmark.py + telemetry.py ─┤  quant tok/s, peak VRAM
                                                     │
                                        cost.py ─────┤  $/1M tokens from tok/s + GPU rate
                                                     ▼
                                          gate.py  (deltas vs gate.yaml)
                                                     ▼
                                        report.py  → scorecard (JSON + Markdown + HTML)
```

The modules under `src/qgate/`:

| Module | Responsibility |
|---|---|
| `registry.py` | Load `models.yaml`, `recipes/`, `eval_suite.yaml`, `gate.yaml`, `hosts.yaml` into typed objects; a typo fails at load time. |
| `quantize.py` | Run one recipe with llm-compressor to a compressed-tensors checkpoint. |
| `evaluate.py` | Run lm-evaluation-harness on a checkpoint; per-task scores in points. |
| `benchmark.py` | Drive vLLM at a fixed request profile; measure tokens/sec. |
| `telemetry.py` | Sample peak VRAM from `nvidia-smi` while the benchmark runs. |
| `cost.py` | Dollars per million tokens from measured tok/s and the host rate. |
| `hardware.py` | Detect the GPU, print its datasheet row, flag NVFP4 as Blackwell-only. |
| `gate.py` | Compare deltas to `gate.yaml`; return `SHIP` / `BLOCK` / `UNSUPPORTED`. |
| `report.py` | Assemble the scorecard, validate it against the schema, render Markdown and HTML. |
| `pipeline.py` | The end-to-end sequence per candidate; the baseline is measured once and reused. |
| `versions.py` | Resolve the stack versions written into every scorecard header. |

The accuracy side of the gate runs through lm-evaluation-harness. The efficiency side runs
through vLLM and lives in `harness/`, whose `run_harness.py` measures throughput, VRAM, and
cost for one checkpoint on its own.

## What you build

- A recipe layer that quantizes a model four ways from one config format.
- An evaluation layer that scores baseline and quant on the same suite, with a hard
  reasoning task in it so a silent regression is caught.
- A measurement harness that produces throughput, peak VRAM, and a computed cost per token.
- A gate that turns those deltas into a `SHIP` / `BLOCK` decision against explicit
  thresholds, and a scorecard that labels every cell.
- The same gate wired as a CI check, so a quant that regresses reasoning cannot merge.

## The models and recipes

The recommended default for a single-node run is **Llama 4 Scout** (17B active, 16 experts,
109B total), or **Llama 3.1 8B** if you want a dense model with published quant-recovery
figures to compare against. **GLM-4.6** and **Llama 4 Maverick** need multi-GPU or
large-VRAM hosts; the gate logic is identical for them. Model facts and their attribution
are pinned in `FACTS.md`.

The four recipes are in `configs/recipes/`:

- `fp8_w8a8.yaml`: FP8 W8A8, per-tensor symmetric, UltraChat calibration.
- `int4_awq_w4a16.yaml`: AWQ, weight-only 4-bit, group size 128.
- `int4_gptq_w4a16.yaml`: GPTQ, weight-only 4-bit, group size 128.
- `nvfp4.yaml`: NVFP4 (E2M1, 16-value blocks, FP8 E4M3 block scale), Blackwell only.

## Step by step

1. **Install.** The config, gate, cost, report, and schema layers need only `pyyaml`,
   `jsonschema`, and `numpy`. The GPU work (quantize, evaluate, benchmark) needs the full
   stack in `requirements.txt`.
2. **Smoke test the wiring.** `make smoke` loads every config, runs the gate decision both
   ways (a small drop ships, a reasoning breach blocks), builds a scorecard, and validates
   it and the shipped example against the schema. It uses a GPU if one is present, but it
   passes without one.
3. **Evaluate the baseline.** The pipeline scores the full-precision model on the suite and
   benchmarks it once, then reuses that baseline for every candidate.
4. **Quantize each candidate.** One recipe at a time, llm-compressor writes a
   compressed-tensors checkpoint that vLLM loads directly.
5. **Evaluate and benchmark each candidate.** The same suite, the same request profile.
6. **Gate.** The deltas go to `gate.py`, which returns the verdict and the binding
   constraint.
7. **Read the scorecard.** One JSON, Markdown, and HTML card per candidate lands in
   `results/`, every cell labelled.

## Reproduce

Set up the config layer and run the tests and the smoke gate. These need no GPU:

```bash
python -m pip install -e .
python -m pip install pytest
make test          # gate, cost, registry, and schema tests
make smoke         # wiring: a small drop ships, a reasoning breach blocks
```

On a CUDA host, install the GPU stack and run the full gate. Llama 4 Scout or Llama 3.1 8B
run the whole gate on a single modern GPU:

```bash
python -m pip install -r requirements.txt
export HF_TOKEN=...        # from your environment; never committed

# baseline -> quantize -> eval -> benchmark -> gate -> scorecard, for three candidates
python scripts/run_gate.py \
  --model llama-4-scout \
  --recipes fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16 \
  --limit 500 \
  --dollars-per-hour 2.50     # your cloud's rate, for the cost figure
```

The NVFP4 candidate needs a Blackwell GPU. On a non-Blackwell host the harness marks it
`UNSUPPORTED` rather than failing it:

```bash
python scripts/run_gate.py --model llama-4-scout --recipes nvfp4 --limit 500
```

NVFP4 on Blackwell also wants the NVIDIA toolchain. Install ModelOpt from `requirements.txt`
and TensorRT-LLM from NVIDIA's index:

```bash
python -m pip install --extra-index-url https://pypi.nvidia.com tensorrt-llm
```

Measure one checkpoint's efficiency on its own with the harness:

```bash
python harness/run_harness.py \
  --checkpoint meta-llama/Llama-3.1-8B-Instruct \
  --dollars-per-hour 2.50 \
  --out results/baseline_efficiency.json
```

Run it in a container on a GPU host:

```bash
docker compose run --rm gate \
  python scripts/run_gate.py --model llama-4-scout \
    --recipes fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16 --limit 500
```

## Results

The narrative the gate is built to demonstrate has three parts. The reference column is
published, cited, and not this project's result. The measured column is what you produce by
running the reproduce commands above; it ships empty.

### Result 1: FP8 ships

FP8 W8A8 roughly halves memory and can roughly double throughput versus 16-bit at a small
accuracy cost, so the efficiency gates pass and the accuracy drop stays under a point. The
precedent: Llama-3.1-405B-Instruct-FP8-dynamic recovers **99.91%** of the BF16 OpenLLM
average (86.55 versus 86.63), with MMLU 5-shot at 99.91% recovery and Winogrande 5-shot at
100.2%, quantized with LLM Compressor and evaluated with lm-evaluation-harness on vLLM.

| Row | Accuracy recovery | Throughput ratio | Peak VRAM ratio | Verdict |
|---|---|---|---|---|
| Published reference (Llama-3.1-405B-FP8) | 99.91% of BF16 | (not stated) | (not stated) | precedent for SHIP |
| You will measure (your model, FP8) | run the harness | run the harness | run the harness | run the harness |

### Result 2: INT4 (AWQ / GPTQ) is blocked

Weight-only 4-bit wins on memory, but it can drop a hard reasoning task past the threshold.
The precedent, from "Quantization Meets Reasoning": AWQ and GPTQ introduce up to **32.39%**
degradation (average 11.31%) on Llama-3 for numerical-computation and reasoning-planning
tasks, and **3-bit AWQ drops MATH-500 from 85.6% to 47.0%** while inflating chain-of-thought
length from about 5.2K to about 23.4K tokens. Final-answer GSM8K is comparatively resilient
(about 84 to 87 percent retention at 4-bit), which is exactly why the suite includes a hard
reasoning task and does not rely on GSM8K alone.

| Row | Hard-reasoning behaviour | Verdict |
|---|---|---|
| Published reference (Quantization Meets Reasoning) | up to 32.39% drop; 3-bit AWQ MATH-500 85.6 to 47.0 | precedent for BLOCK |
| You will measure (your model, INT4-AWQ / INT4-GPTQ) | run the harness | run the harness |

### Result 3: NVFP4 on Blackwell is a measure-it row

NVFP4 is expected to land near FP8. NVIDIA reports NVFP4 within about one point of FP8 on
DeepSeek-R1-0528 (MMLU-PRO 84 versus 85, GPQA Diamond 80 versus 81, LiveCodeBench 76 versus
77, Math-500 98 versus 98), summarized as "1% or less accuracy degradation," with a memory
footprint 3.5 times smaller than FP16 and 1.8 times smaller than FP8. That is a published
reference, not our run. This project's NVFP4 numbers are produced by the harness on your
Blackwell GPU.

| Row | Accuracy vs FP8 | Memory vs FP8 | Verdict |
|---|---|---|---|
| Published reference (NVFP4 vs FP8, DeepSeek-R1-0528) | within about 1 point | 1.8 times smaller | precedent for near-FP8 |
| You will measure (your model, NVFP4 on B200) | run the harness | run the harness | run the harness |

An example scorecard, clearly marked synthetic and never claiming a measured number, is at
`results/example_scorecard.json`. Its measured cells are tagged `synthetic`; a real run tags
them `measured`.

## The gate in CI

`.github/workflows/gate.yml` runs the same gate logic on every pull request. The CI runners
have no GPU, so the job exercises config loading, the gate decision, the cost arithmetic,
and the scorecard schema, and asserts that a reasoning breach blocks. If that logic
regresses, the check fails and the change cannot merge. Wire the full GPU gate as a separate
workflow keyed to a self-hosted GPU runner.

## Scope and limits

The gate catches an aggregate or per-task accuracy drop, a throughput regression, and a
VRAM regression, against thresholds you set. It does not catch a distribution shift the
evaluation suite does not cover, a task you left out, or hardware you do not have. NVFP4
needs Blackwell; on other GPUs its row is `UNSUPPORTED`, not a pass or a fail. The
dollars-per-token figure is computed from a measured tokens/sec and a GPU rate you supply;
there is no default price in this repository.

## Citations

Quantization formats and recovery precedents:

- Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and
  Acceleration," MLSys 2024. https://arxiv.org/abs/2306.00978
- "Quantization Meets Reasoning" (AWQ/GPTQ degradation on reasoning tasks; 3-bit AWQ
  MATH-500 85.6 to 47.0). https://arxiv.org/html/2505.11574v4 and
  https://arxiv.org/pdf/2501.03035
- Neural Magic, Llama-3.1-405B FP8-dynamic (99.91% OpenLLM recovery).
  https://huggingface.co/neuralmagic/Meta-Llama-3.1-405B-FP8
- NVIDIA, "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference" (E2M1,
  16-value blocks, NVFP4 vs FP8 on DeepSeek-R1-0528, memory ratios).
  https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/

Tooling:

- llm-compressor. https://github.com/vllm-project/llm-compressor
- vLLM. https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/
- NVIDIA TensorRT Model Optimizer (ModelOpt).
  https://www.spheron.network/blog/tensorrt-model-optimizer-modelopt-quantization-guide/
- TensorRT-LLM. https://github.com/NVIDIA/TensorRT-LLM
- lm-evaluation-harness. https://github.com/EleutherAI/lm-evaluation-harness

Models:

- Meta, "The Llama 4 herd" (Scout 17B/16E/109B, Maverick 17B/128E/400B).
  https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Z.ai, GLM-4.6 docs (200K context, 128K max output). https://docs.z.ai/guides/llm/glm-4.6
  (parameter counts are third-party aggregator figures, not vendor-published; see `FACTS.md`)

Hardware:

- NVIDIA H100 specs. https://www.spheron.network/blog/nvidia-h100-specs/
- NVIDIA B200 (Lenovo Press). https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu
- NVIDIA DGX B200. https://www.nvidia.com/en-us/data-center/dgx-b200/

```bibtex
@software{vizuara_quantization_accuracy_gate,
  title  = {Quantization with an accuracy gate},
  author = {Vizuara AI Labs},
  year   = {2026},
  note   = {FP8, INT4 (AWQ/GPTQ), and NVFP4 candidates behind an automated accuracy,
            throughput, and VRAM gate. Every scorecard cell is labelled measured,
            reference, or unsupported.},
  url    = {https://github.com/VizuaraAI}
}
```

## License

MIT. See `LICENSE`.
