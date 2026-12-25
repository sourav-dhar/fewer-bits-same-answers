# FACTS.md — Quantization with an accuracy gate

The single source of truth for this capstone. The repo, the website, the deck, and the
book all draw their numbers, names, and claims from this file. If any surface states a
number, it comes from here. If a number is not here, the surface describes the trend in
words or points the reader at the harness.

## The grounding rule (read before using any number)

Every number in a Vizuara surface is one of two kinds, and it is always labelled as one:

1. **A published reference** — a figure from a paper, vendor datasheet, or model card,
   carried with its source URL. These describe *other people's* runs on *their* hardware.
   They set expectations. They are not this project's results.
2. **A "measure with the harness" value** — a number this project produces on the
   reader's own GPU. We cannot run production GPUs in this authoring environment, so we
   do not print a throughput, VRAM, latency, or accuracy number as if we measured it.
   Instead we give the exact command that produces it, and the results table carries an
   empty, clearly-marked "you will measure" row.

We do not fabricate benchmark numbers. A sharp, paying student checks. When a precise
value is not pinned below, write "run the harness to measure this on your hardware" and
give the reproduce command, rather than inventing a plausible figure. Reference rows and
measured rows never share a column without a label saying which is which.

---

## Measured in this repository

The numbers this project measures itself will live in `results/measured/`, one scorecard
per candidate, with the commit, model, hardware and versions that produced them. No full
run has completed yet. Documents
quote those files; they are not copied by hand into this one.

---

## 1. The models under test

### GLM-4.6 (primary large model)
- Mixture-of-Experts (MoE) large language model from Z.ai (Zhipu AI).
- **Context window: 200K tokens; maximum output: 128K tokens** (official Z.ai docs).
- Z.ai states GLM-4.6 is "over 30% more efficient than GLM-4.5" in token consumption and
  performs "on par with Claude Sonnet 4/Claude Sonnet 4.6 on several leaderboards"
  (AIME 25, GPQA, LCB v6, HLE, SWE-Bench Verified). The official docs do **not** publish
  parameter counts or numeric benchmark scores. Source (official): https://docs.z.ai/guides/llm/glm-4.6
- **Third-party aggregators report** total parameters ≈ **357B**, active parameters per
  token ≈ **32B**, MoE with ~160 experts (8 active). These figures are **not** from Z.ai
  and must be attributed to the aggregator, not to the model card. Source: https://www.siliconflow.com/models/glm-4-6 · https://llm-stats.com/models/glm-4.6
- **Third-party benchmark numbers** (attribute to the reviewer, not to Z.ai): AIME-25
  ≈ **93.9%**, LiveCodeBench v6 ≈ **82.8%**, SWE-bench Verified ≈ **68.0%**. Source: https://llm-stats.com/models/glm-4.6 · https://medium.com/@leucopsis/glm-4-6-review-0600e9425c73
- An AWQ (INT4) community checkpoint exists, reporting 8-of-160 experts / ~28.72B active
  per token for that build. Source: https://huggingface.co/bullpoint/GLM-4.6-AWQ
- Official weights: https://huggingface.co/zai-org/GLM-4.6

> Honesty note for downstream surfaces: when we name GLM-4.6's size, we say "third-party
> aggregators report ~357B total / ~32B active; Z.ai has not published the count." We do
> not state it as a vendor fact.

### Llama 4 Scout (mid-size MoE, the recommended default for a single-node run)
- **17B active parameters, 16 experts, 109B total parameters**, natively multimodal,
  context window up to **10M tokens**. Released April 2025. Source: https://ai.meta.com/blog/llama-4-multimodal-intelligence/ · https://huggingface.co/blog/llama4-release

### Llama 4 Maverick (larger MoE)
- **17B active parameters, 128 experts, 400B total parameters**, context window
  **1M tokens**. Released April 2025. Source: https://ai.meta.com/blog/llama-4-multimodal-intelligence/

### Llama 3.1 (the reference family for published quant recovery numbers)
- 8B / 70B / 405B dense models. Used below as the models with *published* FP8 and NVFP4
  accuracy-recovery figures, so the results table has a cited reference row that is not
  our own run. Source: https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-FP8

> Practical note: GLM-4.6 and Llama 4 Maverick need multi-GPU / large-VRAM hosts. The
> harness is written so a student can run the *full* gate on Llama 4 Scout (or Llama 3.1-8B)
> on a single modern GPU, and run the *same* recipes against GLM-4.6 when the hardware is
> available. The gate logic is identical regardless of model.

---

## 2. The precision formats

### FP8 (E4M3 / E5M2)
- 8-bit floating point. Weight-and-activation FP8 (W8A8) roughly halves memory and can
  roughly double throughput versus 16-bit, with small accuracy impact.
- FP8 compute needs NVIDIA compute capability > 8.9 (Ada Lovelace, Hopper, Blackwell).
  Source: https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w8a8_fp8/

### INT4 weight-only (W4A16): AWQ and GPTQ
- **AWQ (Activation-aware Weight Quantization)**: weight-only 4-bit. Protecting the ~1% of
  salient weight channels (chosen by activation magnitude, not weight magnitude) sharply
  reduces error; default group size 128. MLSys 2024 Best Paper. Source: https://arxiv.org/abs/2306.00978 · https://github.com/mit-han-lab/llm-awq
- **GPTQ**: layer-wise, second-order (Hessian-based) post-training weight quantization;
  tends to preserve base-model behaviour on in-distribution data.
- Both are supported as recipes in llm-compressor (see §4).

### NVFP4 (Blackwell 4-bit float)
- 4-bit element format **E2M1**. Values in roughly **-6 to 6**. Source: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
- **Two-level scaling**: each **16-value micro-block** gets an FP8 **E4M3** scale, and a
  single **FP32** scale is applied per tensor. Effective **~4.5 bits per value** (one 4-bit
  value plus one FP8 scale shared across 16 values). Source: NVIDIA blog above.
- Contrast: MXFP4 uses 32-element blocks. NVFP4's finer 16-value block is the reason for
  its better accuracy at the same bit width. Source: NVIDIA blog above.
- Runs on Blackwell 5th-generation Tensor Cores. Source: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/

---

## 3. The hardware (specs used for VRAM and $/token math)

### NVIDIA H100 SXM (Hopper — the FP8 baseline host)
- FP8 Tensor Core: **1,979 TFLOPS dense / 3,958 TFLOPS with structural sparsity**.
- **80 GB HBM3**, memory bandwidth **3.35 TB/s**. No native FP4. Source: https://www.spheron.network/blog/nvidia-h100-specs/
- Reference throughput point: TensorRT-LLM has reported 10,000+ output tok/s on H100 with
  FP8 for some configurations (config-dependent, cite as a reference not a target).
  Source: https://introl.com/blog/tensorrt-llm-optimization-nvidia-inference-stack-guide

### NVIDIA B200 (Blackwell — the FP4 / NVFP4 host), per GPU
- FP4 Tensor Core: **9 PFLOPS dense / 18 PFLOPS with structural sparsity**.
- FP8 Tensor Core: **4.5 PFLOPS dense / 9 PFLOPS with sparsity**.
- **180 GB HBM3e**, memory bandwidth **~7.7–8 TB/s**. Source: https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu
- Energy: NVIDIA cites up to 25× (Blackwell) and 50× (Blackwell Ultra) energy-efficiency
  gains versus H100 for the relevant inference workloads. Source: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/

### NVIDIA DGX B200 (8-GPU system, for the aggregate view)
- FP4: **72 PFLOPS dense / 144 PFLOPS sparse**. FP8: **36 PFLOPS dense / 72 PFLOPS sparse**.
- **1,440 GB HBM3e total** (180 GB × 8), **64 TB/s aggregate bandwidth**. Source: https://www.nvidia.com/en-us/data-center/dgx-b200/

> The $/token row is computed, not quoted: `$/1M tokens = (GPU $/hr ÷ 3600) ÷ (tok/s) × 1e6`.
> The harness fills `tok/s` from a real run and takes GPU `$/hr` from a config value the
> student sets to their cloud's actual rate. We do not ship a dollar figure we did not compute.

---

## 4. The toolchain (names pinned; exact versions recorded at run time)

- **llm-compressor** (`llmcompressor`, vllm-project) — applies GPTQ, SmoothQuant, SparseGPT,
  RTN. Schemes include W8A8 (int8 and fp8), W4A16, W4AFP8, and microscale NVFP4 / MXFP4 /
  MXFP8. Produces Hugging Face-compatible `compressed-tensors` checkpoints that vLLM loads
  directly. Source: https://github.com/vllm-project/llm-compressor · https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/compression_schemes/
- **vLLM** (`vllm`) — serving/throughput engine; loads llm-compressor checkpoints for
  accelerated inference and is the throughput/VRAM measurement backend here. Source: https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/
- **TensorRT-LLM** (`tensorrt_llm`, NVIDIA) — PyTorch-backend inference; FP8 on Hopper+,
  FP4 on Blackwell (loads FP4 weights and uses optimized FP4 kernels). Source: https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html · https://github.com/NVIDIA/TensorRT-LLM
- **NVIDIA TensorRT Model Optimizer** (`nvidia-modelopt`, "ModelOpt") — unified PTQ / QAT /
  sparsity / pruning; the path for NVFP4 checkpoints. Source: https://www.spheron.network/blog/tensorrt-model-optimizer-modelopt-quantization-guide/
- **lm-evaluation-harness** (`lm-eval`, EleutherAI) — few-shot evaluation framework; the
  accuracy side of the gate. Tasks used here: MMLU, GSM8K, ARC-Challenge, Winogrande,
  Hellaswag, TruthfulQA, GPQA (0.4.x stable line; the exact installed version is written
  into every scorecard). Source: https://github.com/EleutherAI/lm-evaluation-harness

> Version discipline: `requirements.txt` pins exact versions; `qgate` prints the resolved
> versions of `llmcompressor`, `vllm`, `lm-eval`, `torch`, and the CUDA driver into the
> scorecard header, so a result is always traceable to the stack that produced it.

---

## 5. Published quantization-quality reference numbers (cited; NOT our runs)

These are the reference rows the results table may show, each labelled "published,
<source>." They are what the gate result should be compared against for sanity. They are
not this project's measurements.

### FP8 recovers almost all accuracy (the "ship it" precedent)
- Llama-3.1-405B-Instruct-FP8-dynamic: OpenLLM average **86.55 vs 86.63** BF16 =
  **99.91% recovery**; MMLU 5-shot 99.91% recovery; Winogrande 5-shot 100.2%. Quantized
  with LLM Compressor (per-tensor symmetric, 512 UltraChat calibration sequences),
  evaluated with a lm-evaluation-harness fork + vLLM. Source: https://www.marktechpost.com/2024/07/29/neural-magic-releases-fully-quantized-fp8-version-of-metas-llama-3-1-405b-model-fp8-dynamic-quantization-and-fp8-static-quantization/ · https://huggingface.co/neuralmagic/Meta-Llama-3.1-405B-FP8

### NVFP4 lands within ~1 point of FP8 (the "measure on Blackwell" precedent)
- NVFP4 vs FP8 on DeepSeek-R1-0528, per NVIDIA: MMLU-PRO **84 vs 85**, GPQA Diamond
  **80 vs 81**, HLE **14 vs 15**, LiveCodeBench **76 vs 77**, SciCode **40 vs 40**,
  Math-500 **98 vs 98**, AIME 2024 **91 vs 89** (NVFP4 2 points higher here). NVIDIA
  summarizes this as "1% or less accuracy degradation." Memory footprint: **3.5× smaller
  than FP16, 1.8× smaller than FP8**. Source: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
- NVFP4 training result: a 12B-parameter model trained on 10T tokens in NVFP4 closely
  matched an FP8 baseline; a third-party analysis headlines "same accuracy, 2.3× higher
  throughput" for 4-bit inference (attribute to the analysis, not to us). Source: https://www.tomshardware.com/tech-industry/artificial-intelligence/nvidia-details-efficiency-of-the-nvfp4-format-for-llm-training-new-paper-reveals-how-nvfp4-offers-benefits-over-fp8-and-bf16 · https://medium.com/data-science-collective/nvfp4-same-accuracy-with-2-3x-higher-throughput-for-4-bit-llms-03518ecba108

### INT4 can trip a reasoning gate (the "block it" precedent)
- "Quantization Meets Reasoning" reports that AWQ and GPTQ can introduce up to **32.39%**
  accuracy degradation (average **11.31%**) on Llama-3 for numerical computation and
  reasoning-planning tasks; **3-bit AWQ drops MATH-500 from 85.6% to 47.0%** while
  inflating chain-of-thought length from ~5.2K to ~23.4K tokens. Final-answer GSM8K is
  comparatively resilient (~84–87% retention at 4-bit), so the eval suite must include a
  *hard* reasoning task, not only GSM8K, for the gate to catch the regression. Source: https://arxiv.org/html/2505.11574v4 · https://arxiv.org/pdf/2501.03035

> The narrative the gate is built to demonstrate, grounded in the three precedents above:
> **FP8 shows a large throughput/VRAM win at a sub-1-point accuracy cost → the gate ships
> it. INT4 (AWQ/GPTQ) can degrade hard-reasoning accuracy past the threshold → the gate
> blocks it. NVFP4 on Blackwell is expected to land near FP8 → but its numbers are a
> "measure on your Blackwell GPU" row, produced by the harness, not quoted here.**

---

## 6. The gate contract (the numbers that are policy, not measurement)

These are **configuration defaults**, set by us in `configs/gate.yaml`, not measured
quantities. A student changes them for their own risk tolerance.

- **Accuracy gate**: a quant is blocked if the drop versus the full-precision baseline
  exceeds the threshold on *any* gated task. Default thresholds: overall-average drop
  ≤ **1.0** point; each reasoning task (GSM8K, MMLU-PRO / hard-math, GPQA) drop ≤ **1.0**
  point; each general task drop ≤ **2.0** points. (Thresholds are a policy choice; the
  published precedents in §5 are why ~1 point is a defensible line for FP8/NVFP4 and why
  INT4 on a hard reasoning task can breach it.)
- **Throughput gate**: ship only if measured tokens/sec improve by ≥ **1.3×** over the
  baseline on the same host.
- **VRAM gate**: ship only if measured peak VRAM drops by ≥ **1.3×** (FP8 target ~2×;
  W4A16 target ~3–4× on weights; NVFP4 ~3.5× vs FP16 per §5, to be confirmed by measurement).
- **Decision**: `SHIP` only if the accuracy gate passes **and** both efficiency gates pass;
  otherwise `BLOCK`, with the failing task and the measured drop named in the report.

---

## 7. Hard editorial constraints (so the four surfaces stay honest)

- Never present a throughput, latency, VRAM, or accuracy number as this project's result
  unless it came out of the harness on a real run. In the authoring environment it did not,
  so those cells stay as "measure with the harness" with the command beside them.
- GLM-4.6 parameter counts and benchmark scores are third-party; always attributed as such.
- Reference numbers (§5) are always labelled "published, <source>," never merged into a
  "measured" column.
- The $/token figure is computed from a measured `tok/s` and a student-supplied GPU rate;
  we never quote a standalone dollar-per-token number.
- Blackwell/NVFP4 rows are explicitly gated on "you have a Blackwell GPU"; on non-Blackwell
  hardware the harness marks them `unsupported`, not `failed`.
