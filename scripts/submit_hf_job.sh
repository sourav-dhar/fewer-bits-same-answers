#!/usr/bin/env bash
# Submit a gate run to Hugging Face Jobs. Needs the `hf` CLI and HF_TOKEN in the environment.
#
#   scripts/submit_hf_job.sh qwen2.5-7b-instruct fp8_w8a8,int4_awq_w4a16
#
# Environment: FLAVOR (default rtx-pro-6000), RATE (dollars per hour of that flavor),
# TIMEOUT (default 3h), QGATE_NOISE_FLOOR, QGATE_CALIBRATION_SAMPLES, QGATE_LIMIT, QGATE_PREALLOC_CHECK.
set -euo pipefail

MODEL=${1:?model key from configs/models.yaml}
RECIPES=${2:?comma-separated recipe names}
FLAVOR=${FLAVOR:-rtx-pro-6000}
RATE=${RATE:-2.75}
REPO=${QGATE_REPO:-https://github.com/sourav-dhar/fewer-bits-same-answers}
SHA=$(git rev-parse HEAD)
git branch -r --contains "$SHA" | grep -q . || { echo "push $SHA first" >&2; exit 1; }

hf jobs run --detach --flavor "$FLAVOR" --timeout "${TIMEOUT:-3h}" --secrets HF_TOKEN \
  --env QGATE_GIT_SHA="$SHA" --env QGATE_REPO="$REPO" \
  --env QGATE_MODEL="$MODEL" --env QGATE_RECIPES="$RECIPES" \
  --env QGATE_DOLLARS_PER_HOUR="$RATE" \
  --env QGATE_CALIBRATION_SAMPLES="${QGATE_CALIBRATION_SAMPLES:-512}" \
  --env QGATE_LIMIT="${QGATE_LIMIT:-}" \
  --env QGATE_NOISE_FLOOR="${QGATE_NOISE_FLOOR:-}" \
  --env QGATE_PREALLOC_CHECK="${QGATE_PREALLOC_CHECK:-}" \
  ghcr.io/astral-sh/uv:python3.12-bookworm \
  bash -c "curl -fsSL ${REPO/github.com/raw.githubusercontent.com}/$SHA/scripts/hf_job.sh | bash"
