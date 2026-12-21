#!/bin/bash
# Evaluate Qwen4-35B-A3B (base or merged fine-tune) on the benchmark case sets using the
# vLLM Docker serving script (scripts/train/serve_qwen4.sh).
#
# Usage:
#   MODEL=models/qwen4-dpo OOD=1 PROBE_EXTRA="--think-retry 4000" \
#     bash experiments/agentic/qwen4/eval_qwen4.sh [run_name]
#
# Environment overrides:
#   PYTHON_BIN (python), MODEL (models/qwen4-dpo or empty for base), GPUS (0), PORT (8014),
#   WORKERS_PER_REPLICA (4), OOD (1 for ID+OOD, only for OOD only), EFFORT (low; off disables reasoning),
#   MAX_TOKENS (32000), PROBE_EXTRA (--think-retry 4000), HARNESS_SAM_URL
main() {
  cd "$(dirname "$0")/../../.." || exit 1
  . scripts/run/sam_env.sh
  PY="${PYTHON_BIN:-python} -W ignore"
  N="${1:-qwen4_dpo}"
  E="${EFFORT:-low}"
  if [ "$E" = "off" ]; then
    T="nothink"
    THINK="--no-thinking"
  else
    T="${E}_keep"
    THINK="--effort $E --keep-reasoning"
  fi
  V="work/agentic/v6"
  L="output/logs/agentic/qwen4"
  mkdir -p "$L"
  GPUS="$(echo "${GPUS:-0}" | tr ',' ' ')"
  NG="$(echo "$GPUS" | wc -w)"
  PORT="${PORT:-8014}"
  WPR="${WORKERS_PER_REPLICA:-4}"
  say() { echo "$(date +%H:%M:%S) $*" | tee -a "$L/eval.log"; }

  stop() {
    for g in $GPUS; do docker logs "qwen4-g$g" > "$L/serve_${N}_g$g.log" 2>&1; done
    scripts/train/serve_qwen4.sh stop
  }

  say "$N: serving ${MODEL:-Qwen/Qwen4-35B-A3B} on GPUs $GPUS"
  scripts/train/serve_qwen4.sh "$(echo "$GPUS" | tr ' ' ',')" "$PORT" > "$L/serve_$N.log" 2>&1 || {
    say "$N: container failed to start"
    stop
    return 1
  }

  i=0
  for g in $GPUS; do
    until [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "127.0.0.1:$((PORT + i))/health")" = 200 ]; do
      sleep 10
      [ "$(docker inspect -f '{{.State.Running}}' "qwen4-g$g" 2>/dev/null)" = true ] || {
        say "$N: replica on GPU $g died"
        stop
        return 1
      }
    done
    i=$((i + 1))
  done
  say "$N: $NG replica(s) ready"

  cases() {
    local PIDS=() k
    for k in $(seq 0 $((NG - 1))); do
      $PY scripts/run/agentic_probe.py run --cases "$1" --out "$2" --model qwen4-35b-a3b \
        --endpoint "http://127.0.0.1:$((PORT + k))/v1" --mode agent --harness 2 --max-calls 16 \
        --workers "$WPR" --shard "$k/$NG" $THINK --temperature 0 --max-tokens "${MAX_TOKENS:-32000}" \
        --inline --max-turns 30 ${PROBE_EXTRA:-} > "$L/eval_${3}_${N}_$k.log" 2>&1 &
      PIDS+=($!)
    done
    wait "${PIDS[@]}"
    say "$N, $4: $(ls "$2"/*/trajectory.json 2>/dev/null | wc -l) of $($PY -c "import json; print(len(json.load(open('$1'))))") episodes"
  }

  if [ "${OOD:-}" != "only" ]; then
    cases "$V/test/cases.json" "$V/test/${N}_$T" test "ID (CTC/DeepSea/DNN/TOIAM)"
    cases work/agentic/eval2/cases.json "work/agentic/eval2/v6_${N}_$T" ce "ComplexEye"
  fi
  if [ -n "${OOD:-}" ]; then
    cases "$V/ood_bsub/cases.json" "$V/ood_bsub/${N}_$T" bsub "B. subtilis"
    cases "$V/ood_epicure/cases.json" "$V/ood_epicure/${N}_$T" epicure "EpiCure"
  fi
  stop
  say "$N: done"
}
main "$@"
exit $?
