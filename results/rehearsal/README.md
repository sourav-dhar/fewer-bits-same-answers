# Rehearsal run: not results

One Hugging Face Job (`6b2ec0371ba84414f293d88d`, RTX PRO 6000, commit `7291962`) run to
prove that all four recipes quantize, evaluate, benchmark and gate on real hardware.

It used **16 calibration samples and 8 questions per task** (57 for MMLU, one per subject), so:

- the accuracy figures and verdicts in these cards mean nothing about the recipes;
- the throughput figures predate a fix to the benchmark prompts and should not be quoted;
- the **peak memory** readings are real: they depend on the weights and the pinned 4 GB KV
  cache, not on the sample size.

The full study is not yet run. See `docs/REPRODUCE.md`.
