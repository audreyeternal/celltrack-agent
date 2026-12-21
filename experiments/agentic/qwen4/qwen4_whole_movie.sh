#!/bin/bash
# Run Qwen4-35B-A3B-DPO whole-movie proofreading (Round 1 + Round 2) across all 110 held-out test movies.
#
# Usage:
#   MODEL=models/qwen4-dpo GPUS="0,1,2,3" bash experiments/agentic/qwen4/qwen4_whole_movie.sh [run_name]
#
# Outputs:
#   work/agentic/compose/<movie>_<run_name>[_r2pair]
#   work/agentic/v6/whole_movie_eval_<run_name>.{json,md}
#
# Environment overrides:
#   PYTHON_BIN (python), SAM_PYTHON_BIN (python), MODEL (models/qwen4-dpo), GPUS (0), PORT (8014),
#   REPS (1), MAX_SEQS (64), GPU_UTIL (0.8), WORKERS (64), MOVIES (16), QUOTA (1.0),
#   COLLECTIONS ("ComplexEye EpiCure DeepSea CTC02 DNN Bsub TOIAM"), EVAL (1)
main() {
  cd "$(dirname "$0")/../../.." || exit 1
  . scripts/run/sam_env.sh
  PY="${PYTHON_BIN:-python} -W ignore"
  SAMPY="${SAM_PYTHON_BIN:-${PYTHON_BIN:-python}}"
  N="${1:-qwen4_dpo}"
  M="${MODEL:-models/qwen4-dpo}"
  REPS="${REPS:-1}"
  MAX_SEQS="${MAX_SEQS:-64}"
  GPU_UTIL="${GPU_UTIL:-0.8}"
  WORKERS="${WORKERS:-64}"
  MOVIES="${MOVIES:-16}"
  QUOTA="${QUOTA:-1.0}"
  GPUS="$(echo "${GPUS:-0}" | tr ',' ' ')"
  PORT="${PORT:-8014}"
  COLS="${COLLECTIONS:-ComplexEye EpiCure DeepSea CTC02 DNN Bsub TOIAM}"
  LK="output/logs/agentic/qwen4"
  L="output/logs/agentic/whole_movie_$N"
  mkdir -p "$L" "$LK"
  say() { echo "$(date +%H:%M:%S) qwen4 whole-movie: $*" | tee -a "$LK/whole_movie.log"; }

  names() {
    local g r
    for g in $GPUS; do
      for r in $(seq 0 $((REPS - 1))); do
        [ "$r" = 0 ] && echo "qwen4-g$g" || echo "qwen4-g${g}r$r"
      done
    done
  }

  STARTED_SAM=()
  stop_all() {
    local c p
    for c in $(names); do docker logs "$c" > "$L/serve_$c.log" 2>&1; done
    scripts/train/serve_qwen4.sh stop
    for p in "${STARTED_SAM[@]}"; do pkill -f "harness.agentic.sam serve --port $p$" 2>/dev/null || true; done
  }

  [ -f "$M/config.json" ] || { say "missing model config at $M/config.json, FAILED"; return 1; }

  # Start one SAM 2 service per configured GPU if not already listening
  cards=($GPUS)
  SAM_LIST=""
  for k in "${!cards[@]}"; do
    p=$((8771 + k))
    SAM_LIST="${SAM_LIST}${SAM_LIST:+,}http://127.0.0.1:$p"
    if ! ss -ltn | grep -q ":$p "; then
      CUDA_VISIBLE_DEVICES="${cards[$k]}" nohup "$SAMPY" -m harness.agentic.sam serve --port "$p" > "$L/sam_$p.log" 2>&1 &
      STARTED_SAM+=("$p")
    fi
  done
  export HARNESS_SAM_URL="${HARNESS_SAM_URL:-$SAM_LIST}"

  say "$N: serving $M ($REPS replica(s) x $MAX_SEQS seqs on GPUs $GPUS)"
  MODEL="$M" REPS="$REPS" MAX_SEQS="$MAX_SEQS" GPU_UTIL="$GPU_UTIL" \
    scripts/train/serve_qwen4.sh "$(echo "$GPUS" | tr ' ' ',')" "$PORT" > "$L/serve.log" 2>&1 || {
      say "$N: container failed to start"
      stop_all
      return 1
    }

  i=0
  EP=""
  for c in $(names); do
    until [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "127.0.0.1:$((PORT + i))/health")" = 200 ]; do
      sleep 10
      [ "$(docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null)" = true ] || {
        say "$N: replica $c died"
        stop_all
        return 1
      }
    done
    curl -s -m 300 "127.0.0.1:$((PORT + i))/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"qwen4-35b-a3b","max_tokens":4,"messages":[{"role":"user","content":"Say ok."}]}' > /dev/null
    EP="${EP}${EP:+,}http://127.0.0.1:$((PORT + i))/v1"
    i=$((i + 1))
  done

  say "$N: $i replica(s) ready; running whole-movie repair"
  $PY experiments/agentic/whole_movie_all.py --collections $COLS --name "$N" --model qwen4-35b-a3b --endpoint "$EP" \
    --think-retry 4000 --max-total-workers "$WORKERS" --movies "$MOVIES" --quota-scale "$QUOTA" \
    > "$L/driver_all.log" 2>&1
  rc=$?
  stop_all

  if [ "${EVAL:-1}" != 0 ]; then
    $PY experiments/agentic/whole_movie_eval.py --jobs "${EVAL_JOBS:-24}" \
      --methods tracker "run:$N" "run:${N}_r2pair" \
      --json "work/agentic/v6/whole_movie_eval_$N.json" \
      --md "work/agentic/v6/whole_movie_eval_$N.md" > "$L/eval.log" 2>&1
    say "$N: scored -> work/agentic/v6/whole_movie_eval_$N.md"
  fi
  return $rc
}
main "$@"
exit $?
