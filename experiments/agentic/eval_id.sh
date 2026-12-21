#!/bin/bash
# Evaluate a local Qwen3.8-27B model on both in-distribution test case sets:
#   - work/agentic/eval2/cases.json (ComplexEye, 173 cases)
#   - work/agentic/v6/test/cases.json (CTC 02, DeepSea, DNN, TOIAM, 214 cases)
#
# Usage:
#   bash experiments/agentic/eval_id.sh [model_dir] [run_name]
#
# Environment overrides:
#   PYTHON_BIN (python), GPUS (0), TP (1), GPU_UTIL (0.8), PORT (8069), WORKERS (8),
#   EFFORT (low; set EFFORT=off to disable reasoning), HARNESS_SAM_URL (http://127.0.0.1:8771)
set -u
cd "$(dirname "$0")/../.." || exit 1
. scripts/run/sam_env.sh

PY="${PYTHON_BIN:-python} -W ignore"
M="${1:-models/qwen38-dpo}"
N="${2:-agent_dpo}"
E="${EFFORT:-low}"
GPUS="${GPUS:-0}"
TP="${TP:-1}"
PORT="${PORT:-8069}"
WORKERS="${WORKERS:-8}"
L="output/logs/agentic/eval_id"
mkdir -p "$L"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$L/eval.log"; }

say "$N: serving $M on GPUs $GPUS (port $PORT)"
TP="$TP" GPU_UTIL="${GPU_UTIL:-0.8}" \
  setsid nohup scripts/train/serve_qwen38.sh "$M" "$GPUS" "$PORT" > "$L/serve_${N}_${E}.log" 2>&1 &
SP=$!
stop() {
  kill -TERM -- -$SP 2>/dev/null || true
  sleep 10
  kill -KILL -- -$SP 2>/dev/null || true
}
trap stop EXIT

until curl -s "127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; do
  sleep 10
  kill -0 $SP 2>/dev/null || { say "$N: server died, FAILED"; exit 1; }
done

if [ "$E" = "off" ]; then
  SUFFIX="${N}_off"
  THINK=(--no-thinking)
else
  SUFFIX="${N}_${E}_keep"
  THINK=(--effort "$E" --keep-reasoning)
fi

$PY scripts/run/agentic_probe.py run \
  --cases work/agentic/v6/test/cases.json \
  --out "work/agentic/v6/test/$SUFFIX" \
  --model "${SERVED_MODEL_NAME:-qwen3.8-27b}" \
  --endpoint "http://127.0.0.1:$PORT/v1" \
  --mode agent --harness 2 --max-calls 16 --workers "$WORKERS" \
  "${THINK[@]}" --temperature 0 --max-tokens 32000 --inline --max-turns 30 \
  > "$L/eval_test_${SUFFIX}.log" 2>&1
RC1=$?

$PY scripts/run/agentic_probe.py run \
  --cases work/agentic/eval2/cases.json \
  --out "work/agentic/eval2/v6_$SUFFIX" \
  --model "${SERVED_MODEL_NAME:-qwen3.8-27b}" \
  --endpoint "http://127.0.0.1:$PORT/v1" \
  --mode agent --harness 2 --max-calls 16 --workers "$WORKERS" \
  "${THINK[@]}" --temperature 0 --max-tokens 32000 --inline --max-turns 30 \
  > "$L/eval_ce_${SUFFIX}.log" 2>&1
RC2=$?

say "$N: done (rc_test=$RC1, rc_ce=$RC2)"
[ "$RC1" = 0 ] && [ "$RC2" = 0 ]
