<p align="center">
  <img src="docs/assets/masthead.svg" alt="Fewer bits, same answers? A release gate for quantized language models" width="100%">
</p>

<p align="center">
  <a href="https://github.com/sourav-dhar/fewer-bits-same-answers/actions/workflows/ci.yml"><img src="https://github.com/sourav-dhar/fewer-bits-same-answers/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.14">
  <img src="https://img.shields.io/badge/vLLM-0.36-8E3FC4" alt="vLLM 0.36">
  <img src="https://img.shields.io/badge/llm--compressor-0.15-1F4FA3" alt="llm-compressor 0.15">
  <img src="https://img.shields.io/badge/lm--eval-0.4.13-0F8F68" alt="lm-eval 0.4.13">
  <img src="https://img.shields.io/badge/Hugging%20Face-Jobs-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Jobs">
  <img src="https://img.shields.io/badge/NVIDIA-Blackwell-76B900?logo=nvidia&logoColor=white" alt="NVIDIA Blackwell">
  <img src="https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/lint-ruff-6340AC?logo=ruff&logoColor=white" alt="Ruff">
  <img src="https://img.shields.io/badge/license-MIT-14140F" alt="MIT licence">
</p>

<p align="center">
  <b>In this issue</b><br>
  <a href="#the-verdicts">The verdicts</a> ·
  <a href="#the-idea">The idea</a> ·
  <a href="#the-method">The method</a> ·
  <a href="#corrections">Corrections</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#how-it-is-built">How it is built</a> ·
  <a href="#contribute">Contribute</a>
  <br>
  <a href="https://sourav-dhar.github.io/fewer-bits-same-answers/">Read it on the web</a>
</p>

---

## The verdicts

> [!NOTE]
> Figures in this section are written by a script from scorecard files. Nothing is typed by
> hand, and CI fails if the page and the scorecards disagree.

<!-- status:start -->
> [!IMPORTANT]
> **No accuracy result exists yet, so none is shown.** The full run was cancelled when
> the Hugging Face account ran out of job credit. The command that produces the results
> is in [docs/REPRODUCE.md](docs/REPRODUCE.md), tracked in [#20](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/20).

A rehearsal on the same Blackwell GPU did run all four recipes end to end. With 8
questions per task (57 for MMLU) its accuracy means nothing, but its peak-memory readings are real
([cards and caveats](results/rehearsal)):

| Recipe | Peak memory, full model | Peak memory, quantized | Saved | Gate asks for |
|---|---:|---:|---:|---:|
| FP8 | 23.0 GB | 17.3 GB | 1.33x | 1.30x |
| INT4 AWQ | 23.0 GB | 13.9 GB | 1.65x | 1.30x |
| INT4 GPTQ | 23.0 GB | 13.9 GB | 1.65x | 1.30x |
| NVFP4 | 23.0 GB | 14.4 GB | 1.59x | 1.30x |
<!-- status:end -->

<!-- provenance:start -->
<!-- provenance:end -->

<!-- results:start -->
<!-- results:end -->

<!-- charts:start -->
<!-- charts:end -->

---

## The idea

A quantized model stores its weights in fewer bits. It gets lighter, often faster, and
cheaper to serve. It also becomes a slightly different model, and the difference does not
announce itself: a chat still looks fine while a hard question is now answered wrongly.

> ### *“The smaller model is good enough” is a claim. This repository asks it for proof.*

The full model and the candidate answer the same questions. Speed and memory are measured
on the same machine. A rule written down in advance decides, and **anything that was not
measured counts against the candidate.**

### The thirty-second film

<p align="center"><a href="docs/assets/explainer.mp4"><img src="docs/assets/explainer.gif" alt="Animated explainer of the question, the method and what was fixed" width="100%"></a><br>
<sub>Click for the MP4.</sub></p>

### In the terminal

<p align="center"><img src="docs/assets/demo.gif" alt="Terminal demo: the smoke test, then the gate deciding on three made-up candidates" width="92%"></p>

---

## The method

<p align="center"><img src="docs/assets/pipeline.svg" alt="Baseline, quantize, evaluate, benchmark, gate, scorecard" width="100%"></p>

<p align="center"><img src="docs/assets/formats.svg" alt="Bit layouts of BF16, FP8, INT4 and NVFP4" width="100%"></p>

### The rule

```mermaid
flowchart TD
    A[Candidate] --> B{Can this GPU run the format?}
    B -- no --> U[UNSUPPORTED]
    B -- yes --> C{Every task scored,<br/>every number finite?}
    C -- no --> X[BLOCK]
    C -- yes --> D{Average drop ≤ 1 pt,<br/>reasoning ≤ 1 pt, general ≤ 2 pt?}
    D -- no --> X
    D -- yes --> E{Speed ≥ 1.3× and<br/>memory saved ≥ 1.3×?}
    E -- no --> X
    E -- yes --> S[SHIP]
    style S fill:#0F8F68,color:#fff,stroke:#0F8F68
    style X fill:#B3261E,color:#fff,stroke:#B3261E
    style U fill:#8C8B7E,color:#fff,stroke:#8C8B7E
```

The thresholds are policy, not science: they live in [`configs/gate.yaml`](configs/gate.yaml).

### Evidence beside the verdict

A one-point line is narrower than the noise of a few hundred questions, so the scorecard
does not stop at two averages. For each task it also records:

| Column | What it tells you |
|---|---|
| **Answers changed** | the share of questions where the chosen answer differs, even if the average held |
| **95% interval** | a paired bootstrap on the drop: both models saw the same questions |
| **Full vs itself** | how often the full model disagrees with its own earlier run, the noise floor |
| **Right→wrong, wrong→right** | movement in each direction |

---

## Corrections

*A magazine prints what it got wrong. These were found while turning the starter code into
a measured study, and each has an issue, a test and a fix.*

| What was wrong | Why it mattered | Record |
|---|---|---|
| The gate said `SHIP` with no scores at all, or with `NaN` | a broken eval would have released the model | [#2](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/2) |
| vLLM reserves most of the card for both models (found by reading the code; GPU confirmation pending, [#20](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/20)) | the memory comparison could not mean anything | [#3](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/3) |
| A host without a GPU crashed; H100 was never recognised | wrong reports on common machines | [#4](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/4) · [#5](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/5) |
| The pinned libraries could not produce NVFP4; `group_size` was ignored | one of four recipes could not run | [#7](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/7) |
| "First 2000 rows" of MMLU-Pro is about 3 of its 14 subjects | a reasoning score with no maths or physics in it | [#15](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/15) |
| Right-to-wrong counts treated a fractional score as a yes or no | evidence that looked alarming and meant nothing | [#16](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/16) |

---

## Run it

No GPU, a few minutes:

```bash
git clone https://github.com/sourav-dhar/fewer-bits-same-answers
cd fewer-bits-same-answers
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
make lint test smoke
```

On a rented Blackwell GPU:

```bash
export HF_TOKEN=...   # never commit this
scripts/submit_hf_job.sh qwen2.5-7b-instruct fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16,nvfp4
```

The full guide, with your own GPU, Docker, costs and troubleshooting, is
**[docs/REPRODUCE.md](docs/REPRODUCE.md)**.

---

## How it is built

```
configs/            models, recipes, eval suites, gate thresholds, hosts
src/qgate/
  quantize.py       one recipe -> a compressed checkpoint          (llm-compressor)
  evaluate.py       the same questions for every model             (lm-eval on vLLM)
  benchmark.py      tokens per second with a pinned KV cache       (vLLM)
  telemetry.py      peak device memory                             (nvidia-smi)
  isolate.py        each stage in its own process
  stats.py          paired comparison and bootstrap
  gate.py           the decision, a pure function
  report.py         scorecard: JSON (schema-checked), Markdown, HTML
  pipeline.py       the sequence; cli.py is the command line
scripts/            run the gate, submit and collect GPU jobs
tests/              unit · integration · regression · e2e (fake GPU stack)
results/measured/   full-run scorecards (none yet)
docs/               guides, design notes, figure generators
website/            the web edition, deployed by GitHub Pages
```

<p align="center"><img src="docs/assets/stack.svg" alt="The tools used: Python, PyTorch, Hugging Face, NVIDIA, vLLM, llm-compressor, lm-eval, pytest, Ruff, GitHub Actions, Docker, JSON Schema" width="100%"></p>

### The pipeline around the pipeline

| Stage | Workflow | What happens |
|---|---|---|
| Continuous integration | [`ci.yml`](.github/workflows/ci.yml) | lint, four test layers on Python 3.10 to 3.12, a gate smoke test, a secret scan |
| Protection | branch rules | `main` accepts a change only when those checks pass |
| Delivery | [`pages.yml`](.github/workflows/pages.yml) | publishes the web edition on each merge that touches it |
| Release | [`release.yml`](.github/workflows/release.yml) | a `v*` tag tests, builds and publishes |

---

## Contribute

<p align="center"><img src="docs/assets/lifecycle.svg" alt="Issue, branch, failing test, fix, pull request, CI and review, merge" width="100%"></p>

Issue first, failing test second, pull request third. The details, including the test
layers and how to add a model or a recipe, are in **[CONTRIBUTING.md](CONTRIBUTING.md)**.

---

## Honest limits

- One model, `Qwen2.5-7B-Instruct`, on one GPU. A different model can behave differently.
- Limited tasks score a seeded random sample, so scores are not full-benchmark scores.
- ARC uses 5 examples per question here, to fit the GPU budget.
- GPQA is gated and left out of the measured suite.
- Throughput is one request profile: 64 prompts of 512 tokens, 256 out. Yours differs.
- The memory ratio depends on the KV cache size, which is recorded on every card.
- The fake GPU stack in the tests proves wiring, not quantization.
- The gate has no minimum sample count, so a `--limit 1` run can `SHIP` ([#10](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/10)).
- The Docker image has not been built by this project yet.

## Credits and references

This repository began as the **quantization accuracy-gate capstone by
[Vizuara AI Labs](https://github.com/VizuaraAI)** (MIT): the gate rule, the recipes, the
module layout and the original tests are theirs. The first commit is that starter,
unmodified, so everything added since can be read as a diff. The fixes, paired evidence,
test layers, CI/CD, measured run and this edition are new here, built with AI assistance.

- Lin et al., [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978), MLSys 2024
- [Quantization Meets Reasoning](https://arxiv.org/html/2505.11574v4)
- NVIDIA, [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
- [llm-compressor](https://github.com/vllm-project/llm-compressor) · [vLLM](https://github.com/vllm-project/vllm) · [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

Licensed under the [MIT License](LICENSE).
