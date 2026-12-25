# Key commands for the quantization accuracy gate.
#
# `make smoke` and `make test` run without a GPU: they exercise the config, gate, cost,
# report, and schema layers. The `gate` and `harness` targets need a CUDA host.

PYTHON ?= python3
MODEL  ?= llama-4-scout
RECIPES ?= fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16
LIMIT  ?= 500

.PHONY: help
help:
	@echo "Targets:"
	@echo "  make install        Install the package (config layer only)."
	@echo "  make install-gpu    Install the GPU stack (torch, vllm, llmcompressor, lm-eval)."
	@echo "  make test           Run every test layer (no GPU needed)."
	@echo "  make smoke          Smoke test the wiring (no GPU needed; uses a GPU if present)."
	@echo "  make gate           Full gate: MODEL=<key> RECIPES=<csv> LIMIT=<n> (needs a GPU)."
	@echo "  make gate-nvfp4     The NVFP4 candidate (needs a Blackwell GPU)."
	@echo "  make harness        Measure one checkpoint's throughput/VRAM/cost (needs a GPU)."
	@echo "  make report         Re-render the shipped example scorecard to Markdown."
	@echo "  make lint           Ruff lint and format check."
	@echo "  make clean          Remove caches and generated results."

.PHONY: install
install:
	$(PYTHON) -m pip install -e .

.PHONY: install-gpu
install-gpu:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

.PHONY: test test-unit test-integration test-regression test-e2e
test:
	$(PYTHON) -m pytest
test-unit:
	$(PYTHON) -m pytest tests/unit
test-integration:
	$(PYTHON) -m pytest tests/integration
test-regression:
	$(PYTHON) -m pytest tests/regression
test-e2e:
	$(PYTHON) -m pytest tests/e2e

.PHONY: smoke
smoke:
	$(PYTHON) scripts/smoke_test.py

.PHONY: gate
gate:
	$(PYTHON) scripts/run_gate.py --model $(MODEL) --recipes $(RECIPES) --limit $(LIMIT)

.PHONY: gate-nvfp4
gate-nvfp4:
	$(PYTHON) scripts/run_gate.py --model $(MODEL) --recipes nvfp4 --limit $(LIMIT)

.PHONY: harness
harness:
	@test -n "$(CHECKPOINT)" || (echo "set CHECKPOINT=<hf id or path>"; exit 1)
	$(PYTHON) harness/run_harness.py --checkpoint $(CHECKPOINT) $(if $(RATE),--dollars-per-hour $(RATE),)

.PHONY: report
report:
	$(PYTHON) -c "import sys, json; sys.path.insert(0,'src'); from qgate.report import to_markdown; print(to_markdown(json.load(open('results/example_scorecard.json'))))"

.PHONY: lint
lint:
	ruff check .
	ruff format --check .

.PHONY: clean
clean:
	rm -rf .pytest_cache **/__pycache__ src/**/__pycache__ build dist *.egg-info
	find results -type f ! -name '.gitkeep' ! -name 'scorecard.schema.json' ! -name 'example_scorecard.json' -delete
