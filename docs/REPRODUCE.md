# Reproduce

Three levels, from free to measured. Each one is complete on its own.

| Level | Needs | Time | Proves |
|---|---|---|---|
| 1. Verify the logic | any laptop, Python 3.10+ | a few minutes | the gate, the pipeline wiring, the schema |
| 2. Run on rented GPUs | a Hugging Face account with about 10 dollars of job credit (estimate) | about two and a half hours (estimate) | the full study |
| 3. Run on your own GPU | Linux, NVIDIA driver | depends on the card | your model, your hardware |

## 1. Verify the logic (no GPU)

```bash
git clone https://github.com/sourav-dhar/fewer-bits-same-answers
cd fewer-bits-same-answers
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
make lint test smoke
```

`make test` runs the unit, integration, regression and end-to-end layers. The end-to-end
layer runs the real command line against a fake GPU, so no model is downloaded.

## 2. Run the measured study on Hugging Face Jobs

**Status:** the full study has not completed yet. A rehearsal proved the path end to end;
the full run stopped when the account's job credit ran out, so the cost and time above are estimates that no completed run has confirmed. Check your balance first: a job
that runs out of credit is cancelled, and only the scorecards finished by then survive.

The model, `Qwen/Qwen2.5-7B-Instruct`, and every dataset in `eval_suite_open.yaml` are
ungated. You need the `hf` CLI and a token with job permission.

```bash
export HF_TOKEN=...                       # never commit this

# A cheap rehearsal first: 16 calibration samples, 8 questions per task (57 for MMLU, one per subject).
QGATE_CALIBRATION_SAMPLES=16 QGATE_LIMIT=8 TIMEOUT=30m \
  scripts/submit_hf_job.sh qwen2.5-7b-instruct fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16,nvfp4

# The full run.
QGATE_NOISE_FLOOR=1 QGATE_PREALLOC_CHECK=1 \
  scripts/submit_hf_job.sh qwen2.5-7b-instruct fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16,nvfp4

hf jobs logs <job-id> > job.log
python scripts/collect_job.py job.log --out results/measured

# Redraw the figures, tables and film from your cards. ffmpeg must be on your PATH.
python -m pip install -e ".[figures]"
python docs/figures/build.py
python docs/figures/results_md.py
python docs/figures/video.py
```

The script runs the commit you have checked out, so push your changes first. To run a
fork, set `QGATE_REPO` to its URL.

The default hardware is `rtx-pro-6000` (Blackwell), which every recipe can use, at
2.75 dollars an hour when this was written. Check current prices with `hf jobs hardware`,
and set `RATE` to what you pay. On a cheaper `l4x1` or `l40sx1`, drop `nvfp4`: it is
reported `UNSUPPORTED` off Blackwell.

## 3. Run on your own GPU

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

qgate-gate \
  --model qwen2.5-7b-instruct \
  --recipes fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16 \
  --suite eval_suite_open.yaml \
  --noise-floor \
  --dollars-per-hour 2.50
```

Or in a container, which needs the NVIDIA Container Toolkit. The image has not been built
and tested by this project yet.

```bash
cp .env.example .env    # then set HF_TOKEN in it
docker compose run --rm gate qgate-gate --model qwen2.5-7b-instruct \
  --recipes fp8_w8a8 --suite eval_suite_open.yaml
```

The exit code is the number of `BLOCK` verdicts.

## What you get

One scorecard per recipe in the results folder, as JSON, Markdown and HTML, plus
`*.outcomes.json.gz`: each model's score and answer for every question, so you can
recompute any statistic without paying for another run.

## Choosing hardware and models

| Recipe | GPU requirement |
|---|---|
| FP8 | compute capability 8.9 or higher (Ada, Hopper, Blackwell) |
| INT4 AWQ and GPTQ | any recent NVIDIA GPU with enough memory |
| NVFP4 | Blackwell |

For a larger model, raise `--kv-cache-gb` only if the benchmark needs it: the memory ratio
depends on it, because both models carry the same KV cache. The setting is recorded in
each scorecard.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `403` while loading a dataset | the default `eval_suite.yaml` includes GPQA, which is gated: accept its terms on Hugging Face, or use `--suite eval_suite_open.yaml` |
| `403` while loading a Llama model | request access on the model page, or use the Qwen model |
| `throughput not measured` on a card | the benchmark process failed; the reason is in the card's `failures` |
| memory ratio close to 1 | you set `--kv-cache-gb 0`, which lets vLLM reserve most of the card for both models |
| every card says `UNSUPPORTED` | no CUDA GPU was detected |
