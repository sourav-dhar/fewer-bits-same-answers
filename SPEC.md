# SPEC.md — Quantization with an accuracy gate

The blueprint for the four surfaces: the code repo, the website, the slide deck, and the
companion book. Every number and name they use is pinned in `FACTS.md`; this file describes
the shape, not the values. Read `FACTS.md` first.

**What the project is.** Take a mid-size model, quantize it three ways — FP8, then INT4
(AWQ and GPTQ), then NVFP4 on Blackwell — and wrap each candidate in an automated quality
gate. The gate runs the same eval suite (lm-evaluation-harness) on the baseline and on the
quantized model, measures throughput and peak VRAM under vLLM, computes a $/token figure,
and ships the quant only if the accuracy drop stays under threshold while the efficiency
gains clear their bars. FP8 is expected to pass; INT4 is expected to breach the reasoning
threshold and be blocked; NVFP4 is a "measure it on your Blackwell GPU" row. Nothing is
declared a win without a run.

---

## 1. The repository file tree

```
quantization-accuracy-gate/
├── README.md                         Front door: what the gate does, the one-command run, the honest-numbers rule.
├── FACTS.md                          The pinned source of truth (models, formats, hardware, tools, references).
├── SPEC.md                           This blueprint.
├── STYLE.md                          Figure color grammar + the Vizuara voice, copied for the writing/figure agents.
├── LICENSE                           Apache-2.0.
├── pyproject.toml                    Package metadata for the `qgate` module.
├── requirements.txt                  Exact pinned versions: llmcompressor, vllm, lm-eval, torch, nvidia-modelopt, tensorrt_llm.
├── .env.example                      HF_TOKEN and cloud GPU $/hr placeholder; no secret is ever committed.
├── Makefile                          One-liners: `make smoke`, `make gate MODEL=... RECIPE=...`, `make report`.
│
├── configs/
│   ├── models.yaml                   Model registry: GLM-4.6, Llama-4-Scout, Llama-4-Maverick, Llama-3.1-8B (id, size, host needs).
│   ├── eval_suite.yaml               The lm-eval task list, few-shot counts, and per-task sample limits for a fast gate.
│   ├── gate.yaml                     The policy thresholds from FACTS §6 (per-task accuracy drop, throughput ×, VRAM ×).
│   ├── hosts.yaml                    Hardware table (H100, B200, DGX B200) with FLOPs/HBM/bandwidth and $/hr, from FACTS §3.
│   └── recipes/
│       ├── fp8_w8a8.yaml             llm-compressor FP8 W8A8 recipe (per-tensor symmetric, UltraChat calibration).
│       ├── int4_awq_w4a16.yaml       AWQ INT4 weight-only recipe, group size 128.
│       ├── int4_gptq_w4a16.yaml      GPTQ INT4 weight-only recipe (layer-wise, second-order).
│       └── nvfp4.yaml                NVFP4 recipe (16-value blocks, E4M3 block scale) via ModelOpt/llm-compressor; Blackwell only.
│
├── src/qgate/
│   ├── __init__.py                   Package init; exposes the pipeline entry points.
│   ├── registry.py                   Loads models.yaml / recipes / hosts.yaml into typed objects.
│   ├── quantize.py                   Runs one recipe with llm-compressor → a compressed-tensors checkpoint.
│   ├── evaluate.py                   Runs lm-evaluation-harness on a checkpoint → per-task scores JSON.
│   ├── benchmark.py                  Drives vLLM to measure tokens/sec at a fixed batch/seq profile.
│   ├── telemetry.py                  Samples peak VRAM (torch.cuda / nvidia-smi) during the benchmark.
│   ├── cost.py                       $/1M tokens from measured tok/s and the host's $/hr (FACTS §3 formula).
│   ├── hardware.py                   Detects the GPU, prints its FLOPs/HBM row, flags NVFP4 as supported only on Blackwell.
│   ├── gate.py                       The decision: compares deltas to gate.yaml, returns SHIP / BLOCK and the failing task.
│   └── report.py                     Assembles the scorecard (JSON + Markdown + a self-contained HTML card).
│
├── scripts/
│   ├── run_quant.py                  CLI: quantize one model with one recipe.
│   ├── run_eval.py                   CLI: evaluate one checkpoint on the suite.
│   ├── run_gate.py                   CLI: the full pipeline — baseline → quantize → eval → benchmark → gate → report.
│   └── smoke_test.py                 Tiny end-to-end on a small model + 50-sample eval, to prove the wiring before a GPU run.
│
├── tests/
│   ├── test_gate.py                  Gate logic on synthetic scorecards: a small drop ships, a reasoning breach blocks.
│   ├── test_cost.py                  The $/token arithmetic against hand-worked values.
│   ├── test_registry.py             Config loading and validation (unknown recipe, missing host → clear error).
│   └── test_report_schema.py         The scorecard JSON matches its schema and labels every reference vs measured cell.
│
├── .github/workflows/
│   └── gate.yml                      CI: runs the smoke gate on every PR; a BLOCK verdict fails the check.
│
├── results/
│   ├── .gitkeep                      Scorecards land here at run time.
│   ├── scorecard.schema.json         The JSON schema every scorecard validates against.
│   └── example_scorecard.json        A schema-valid illustrative card, clearly marked synthetic — placeholders, not measurements.
│
├── website/                          Surface 2 — the deep site (see §2).
│   ├── index.html                    Single-file static site: hero → method → results → reproduce → citations.
│   ├── assets/                       Shared figures + og image (reused from docs/figures).
│   └── vercel.json                   `{ "cleanUrls": true }`.
│
├── deck/                             Surface 3 — the Slidev lecture (see §3).
│   ├── slides.md                     The deck in the paper aesthetic; reuses the book's figures.
│   ├── vite.config.ts               Widens fs.allow so /figures/* resolve in dev.
│   ├── package.json                  Slidev build/export scripts.
│   └── public/figures/               The shared hand-drawn PNGs, copied in.
│
├── book/                             Surface 4 — the book-forge companion (see §4).
│   ├── manifest.json                 sections → chapters spine for book-forge.
│   ├── articles/                     One markdown file per chapter.
│   ├── gen_figures.py                The threaded Gemini figure renderer (key from env only).
│   └── build.py                      Static reader builder → docs/.
│
└── docs/figures/                     The one shared hand-drawn figure set, reused by website, deck, and book.
```

**The one true sequence.** Baseline eval before candidate eval; quantize before benchmark;
benchmark before gate; gate before report. Everything else — the three recipes, the eval
tasks — runs wide. `run_gate.py` fans the candidates out and collects one scorecard per
candidate, then the gate decides each independently.

**The scorecard is the product.** One JSON object per candidate with three blocks:
`accuracy` (per-task baseline, quant, delta), `efficiency` (tok/s, peak VRAM, $/1M tokens,
each as baseline / quant / ratio), and `verdict` (SHIP or BLOCK, plus the binding
constraint). Every cell is tagged `measured`, `reference`, or `unsupported`, so no reader
mistakes a published precedent for this run's result.

---

## 2. The website content spine

A single-file static `website/index.html` in the house aesthetic (Inter + JetBrains Mono,
the `:root` token block, stat-card grid, two-column figure sections, dark code blocks). The
spine, each section under an `.eyebrow` label:

1. **Hero** — the title, one line of what the gate does, buttons to the code, the deck, and
   the book. The hero image is the scorecard diagram.
2. **The whole idea** — one paragraph: a quant is not free; the gate is the thing that
   refuses to ship a silent quality regression.
3. **Abstract** — the four precisions, the eval suite, the three gates (accuracy,
   throughput, VRAM), and the decision rule, in five sentences.
4. **Method** — the pipeline drawn out: baseline eval → quantize (FP8 / INT4-AWQ /
   INT4-GPTQ / NVFP4) → eval → benchmark → gate → scorecard. Names the tools and where each
   number comes from.
5. **A worked scorecard** — one model, four candidates, the table laid out. The measured
   cells are shown as "run the harness" placeholders with the exact command; the published
   reference rows (FACTS §5) sit in a separate, labelled block beside them.
6. **The gate as CI** — the `gate.yml` idea: the same check runs on a pull request, so a
   quant that regresses reasoning cannot merge.
7. **Results and caveats** — three numbered results, told plainly:
   - *Result 1* — FP8: large efficiency win, sub-1-point accuracy cost → the gate ships it.
     Anchored to the published Llama-3.1 FP8 recovery (99.91%), labelled as the precedent.
   - *Result 2* — INT4 (AWQ/GPTQ): efficiency win, but a hard-reasoning task drops past the
     threshold → the gate blocks it. Anchored to the "Quantization Meets Reasoning" figures.
   - *Result 3* — NVFP4 on Blackwell: expected near FP8, but the row is a "measure on your
     B200" entry, produced by the harness, not quoted.
8. **Scope and limits** — what the gate catches (aggregate and per-task accuracy drops,
   throughput and VRAM regressions) and what it does not (distribution shift the eval suite
   does not cover; a task the student did not include; hardware they do not have). The
   reference-vs-measured distinction is restated here in plain words.
9. **Reproduce** — a dark code block with the real commands: `make smoke`, then
   `python scripts/run_gate.py --model llama-4-scout --recipes fp8,int4_awq,int4_gptq`,
   then the NVFP4 variant gated on a Blackwell host. The GitHub subtree URL appears in the
   hero, here, and the footer — the same canonical URL in all three.
10. **Citation** — a BibTeX block plus the FACTS reference list, so every published number
    on the page resolves to its source.

---

## 3. The slide deck arc

A Slidev deck (`deck/slides.md`) in the paper aesthetic, reusing the book's figures. Section
by section:

1. **Cover** — the title and the one-sentence claim: ship the quant only if quality holds.
2. **Why quantize at all** — memory and throughput pressure; the FP8/INT4/NVFP4 ladder;
   the VRAM and $/token stakes, with the hardware table from FACTS §3.
3. **The four precisions** — FP8 (E4M3/E5M2), INT4 weight-only (AWQ's salient-weight idea,
   GPTQ's second-order idea), and NVFP4 (E2M1, 16-value blocks, E4M3 scale) side by side.
4. **The silent-regression problem** — a quant can keep GSM8K nearly intact yet lose hard
   reasoning; why final-answer accuracy alone hides it (the MATH-500 / CoT-inflation figures).
5. **The eval suite** — lm-evaluation-harness, the task list, few-shot counts, and why a
   hard reasoning task must be in the gate.
6. **The gate** — the three thresholds and the decision rule; the scorecard schema; the
   reference-vs-measured labelling.
7. **The pipeline** — baseline → quantize → eval → benchmark → gate → report, with the tool
   names on each arrow (llm-compressor, vLLM, lm-eval, ModelOpt/TensorRT-LLM).
8. **Reading a scorecard** — FP8 ships, INT4 blocks, NVFP4 measure-on-Blackwell, each with
   the published precedent beside the "you will measure" row.
9. **The gate in CI** — `gate.yml`: the same check on a pull request, quality as a merge gate.
10. **Run it yourself** — the reproduce commands and the honest-numbers rule, closing on
    "measure on your hardware, then decide."

---

## 4. The companion book — chapter list (titles only)

A book-forge companion, five sections. Titles only; each becomes a warm-white article with
hand-drawn figures.

**Section 1 — Why a quant needs a gate**
1. The quant is not free
2. What "accuracy drop" actually means
3. Throughput, VRAM, and dollars per token

**Section 2 — The precisions, from FP16 down to four bits**
4. FP8, and why it is almost free
5. Four bits, weight-only: AWQ and the one percent that matters
6. Four bits, weight-only: GPTQ and second-order error
7. NVFP4 on Blackwell: sixteen values to a block

**Section 3 — Measuring quality without fooling yourself**
8. The evaluation harness, task by task
9. The reasoning trap: when GSM8K lies
10. Reference numbers versus your own numbers

**Section 4 — The gate**
11. Three thresholds and one decision
12. The scorecard: one object, every cell labelled
13. FP8 ships, INT4 is blocked: reading the verdict
14. The gate as a merge check

**Section 5 — On real hardware**
15. Running the full gate on one GPU
16. NVFP4 on a B200: measure, then decide
17. What the gate does not catch
