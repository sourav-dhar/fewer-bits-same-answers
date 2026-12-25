#!/usr/bin/env bash
# Runs inside a Hugging Face Job on a GPU. Submitted by scripts/submit_hf_job.sh.
#
# Results are printed to the job log between markers, so a job that dies or times out
# still keeps every scorecard finished before that point.
set -uo pipefail

: "${QGATE_GIT_SHA:?}" "${QGATE_REPO:?}" "${QGATE_MODEL:?}" "${QGATE_RECIPES:?}"
CAL="${QGATE_CALIBRATION_SAMPLES:-512}"
LIMIT="${QGATE_LIMIT:-}"
OUT=/tmp/qgate-results
WORK=/tmp/qgate-work
mkdir -p "$OUT" "$WORK"

nvidia-smi
git clone -q "$QGATE_REPO" /tmp/repo && cd /tmp/repo && git checkout -q "$QGATE_GIT_SHA" || exit 1
uv venv -q /tmp/venv --python 3.12 || exit 1
# shellcheck disable=SC1091
source /tmp/venv/bin/activate
uv pip install -q -r requirements.txt || exit 1
uv pip install -q --no-deps -e . || exit 1
uv pip freeze > "$OUT/environment.txt"

emit() {
  for f in "$OUT"/*; do
    [ -f "$f" ] || continue
    printf '<<<QGATE_FILE %s>>>\n' "$(basename "$f")"
    base64 -w 200 "$f"
    printf '<<<QGATE_END>>>\n'
  done
}
(while true; do sleep 120; emit; done) &
WATCHER=$!

python scripts/run_gate.py \
  --model "$QGATE_MODEL" --recipes "$QGATE_RECIPES" \
  --suite eval_suite_open.yaml --calibration-samples "$CAL" \
  --results "$OUT" --work-dir "$WORK" \
  --dollars-per-hour "${QGATE_DOLLARS_PER_HOUR:?}" \
  ${QGATE_NOISE_FLOOR:+--noise-floor} \
  ${LIMIT:+--limit "$LIMIT"}
echo "run_gate exit code: $?"
# The exit code counts BLOCK verdicts, so a crash is detected from the missing cards.
EXPECTED=$(echo "$QGATE_RECIPES" | tr ',' '\n' | grep -c .)
WRITTEN=$(find "$OUT" -name "$QGATE_MODEL-*.json" | grep -c .)

# Evidence for issue #3: the same two checkpoints with vLLM's default preallocation.
if [ -n "${QGATE_PREALLOC_CHECK:-}" ]; then
  HF_ID=$(python -c "import sys; sys.path.insert(0,'src'); from qgate.registry import load_registry as l; print(l().model('$QGATE_MODEL').hf_id)")
  python harness/run_harness.py --checkpoint "$HF_ID" --kv-cache-gb 0 \
    --out "$OUT/prealloc-baseline.json"
  python harness/run_harness.py --checkpoint "$WORK/$QGATE_MODEL-fp8_w8a8" --kv-cache-gb 0 \
    --out "$OUT/prealloc-fp8_w8a8.json"
fi

kill "$WATCHER" 2>/dev/null
emit
if [ "$WRITTEN" -lt "$EXPECTED" ]; then
  echo "only $WRITTEN of $EXPECTED scorecards were written" >&2
  exit 1
fi
