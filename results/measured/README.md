# Measured scorecards

**Empty for now: no full run has completed** ([issue #20](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/20)).
This is where its files will go.

Files here are produced by `scripts/collect_job.py` from a GPU job log. Do not edit them by
hand: the README tables, figures and film are generated from them.

| File | Contents |
|---|---|
| `<model>-<recipe>.json` | the scorecard, valid against `../scorecard.schema.json` |
| `<model>-<recipe>.md`, `.html` | the same card, rendered |
| `<model>-*.outcomes.json.gz` | each model's score and answer for every question |
| `prealloc-*.json` | memory with vLLM's default preallocation, to confirm issue #3 on a GPU |
| `environment.txt` | every installed package on the GPU job |
