# A fake GPU stack

Just enough of `torch`, `transformers`, `datasets`, `llmcompressor`, `vllm`, `lm_eval` and
`nvidia-smi` for the real CLI to run end to end on a CPU. Nothing here is a model: the
behaviour of each "checkpoint" comes from the `QGATE_FAKE_SCENARIO` environment variable.
It proves the wiring. It says nothing about quantization.
