# The measurement harness

This directory holds the efficiency side of the gate: the throughput, peak VRAM, and
dollars-per-token numbers. The accuracy side runs through lm-evaluation-harness
(`src/qgate/evaluate.py`); this harness runs through vLLM (`src/qgate/benchmark.py` and
`src/qgate/telemetry.py`).

`run_harness.py` is the runnable entrypoint. Point it at a served checkpoint and it:

1. detects the GPU and prints its FLOPs and HBM row from `configs/hosts.yaml`,
2. drives vLLM at a fixed request profile (a set number of prompts, a fixed input length,
   a fixed output length, with `ignore_eos` so the token count is exact),
3. samples peak device memory from `nvidia-smi` on a background thread while the run is in
   flight, and
4. computes the dollars-per-million-tokens figure from the measured throughput and a GPU
   hourly rate you supply.

## The metric this produces

The honest metric is a JSON object with three measured cells and their labels:

```json
{
  "throughput_tok_s": { "value": 0.0, "kind": "measured" },
  "peak_vram_gb": { "value": 0.0, "kind": "measured", "source": "nvidia-smi" },
  "cost_per_1m_tokens_usd": { "value": 0.0, "kind": "measured" }
}
```

Every value in a real run came out of that run. There is no default throughput, VRAM, or
price in this repository. If there is no GPU, the harness exits without inventing a number.
If you do not pass `--dollars-per-hour`, the cost cell stays `not_measured`.

## Run it

```bash
# baseline (full precision)
python harness/run_harness.py \
  --checkpoint meta-llama/Llama-3.1-8B-Instruct \
  --dollars-per-hour 2.50 \
  --out results/baseline_efficiency.json

# a quantized checkpoint
python harness/run_harness.py \
  --checkpoint checkpoints/llama-3.1-8b-fp8 \
  --dollars-per-hour 2.50 \
  --out results/fp8_efficiency.json
```

The ratio the gate reads is the quant number over the baseline number: throughput
`quant / baseline` (higher is better), VRAM and cost `baseline / quant` (higher means the
quant uses less). `scripts/run_gate.py` measures both baseline and candidate and computes
these ratios for you; `run_harness.py` is the single-checkpoint tool for measuring one at a
time or on its own.
