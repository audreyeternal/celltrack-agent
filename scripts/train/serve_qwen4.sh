#!/bin/bash
# Serve Qwen4-35B-A3B with the official vLLM Docker image (vllm/vllm-openai:qwen4):
# one container per GPU on localhost ports port, port+1, ...
#
# Usage:
#   MODEL=models/qwen4-dpo scripts/train/serve_qwen4.sh [gpus] [port]   # defaults: 0 8014
#   scripts/train/serve_qwen4.sh stop                                    # stop and remove containers
#
# Environment overrides:
#   MODEL (local merged checkpoint; otherwise loads cached Qwen/Qwen4-35B-A3B from HF_HOME),
#   HF_HOME ($HOME/.cache/huggingface), REV, REPS (1), LB_PORT,
#   GPU_UTIL (0.8), MAX_LEN (131072), IMAGES (120), MAX_SEQS (8),
#   KV_DTYPE (nvfp4), INDEXER_KV_DTYPE (fp8), NO_MTP, EXTRA_VLLM_ARGS
set -u

remove() {
  local n c left
  for n in 1 2 3 4 5 6; do
    docker stop -t 30 "$@" > /dev/null 2>&1
    docker rm -f "$@" > /dev/null 2>&1
    left=0
    for c in "$@"; do docker inspect "$c" > /dev/null 2>&1 && left=1; done
    [ "$left" = 0 ] && return 0
    sleep 5
  done
  return 1
}

if [ "${1:-}" = "stop" ]; then
  C="$(docker ps -aq --filter "name=^qwen4-(g[0-9]+(r[0-9]+)?|lb)$")"
  [ -z "$C" ] || remove $C || {
    echo "could not remove: $(docker ps -a --filter 'name=^qwen4-(g[0-9]+(r[0-9]+)?|lb)$' --format '{{.Names}}' | tr '\n' ' ')" >&2
    exit 1
  }
  exit 0
fi

GPUS="${1:-0}"
PORT="${2:-8014}"
HF="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF"

if [ -n "${MODEL:-}" ]; then
  MODEL="$(cd "$MODEL" && pwd)" || exit 1
  [ -f "$MODEL/config.json" ] || { echo "$MODEL: no config.json" >&2; exit 1; }
  MOUNT="-v $MODEL:/model:ro"
  SNAP="/model"
else
  SNAP="$(ls -dt "$HF"/hub/models--Qwen--Qwen4-35B-A3B/snapshots/${REV:-}*/ 2>/dev/null | head -1)"
  if [ -n "$SNAP" ]; then
    MOUNT=""
    SNAP="/root/.cache/huggingface/${SNAP#$HF/}"
  else
    MOUNT=""
    SNAP="Qwen/Qwen4-35B-A3B"
  fi
fi

SPEC=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
[ -z "${NO_MTP:-}" ] || SPEC=()

i=0
for g in $(echo "$GPUS" | tr ',' ' '); do
  for r in $(seq 0 $((${REPS:-1} - 1))); do
    c="qwen4-g$g"
    [ "$r" = 0 ] || c="qwen4-g${g}r$r"
    [ -z "$(docker ps -aq --filter "name=^$c\$")" ] || remove "$c" || { echo "$c: an old container could not be removed" >&2; exit 1; }
    docker run -d --init --name "$c" --gpus "device=$g" --ipc=host \
      -p "127.0.0.1:$((PORT + i)):8000" \
      -v "$HF:/root/.cache/huggingface:ro" $MOUNT \
      -e HF_MODULES_CACHE=/tmp/hf_modules -e VLLM_USE_RUST_FRONTEND=1 \
      vllm/vllm-openai:qwen4 "$SNAP" \
      --served-model-name qwen4-35b-a3b --host 0.0.0.0 --port 8000 \
      --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 \
      --max-model-len "${MAX_LEN:-131072}" --gpu-memory-utilization "${GPU_UTIL:-0.8}" --max-num-seqs "${MAX_SEQS:-8}" \
      --disable-flashinfer-autotune --kv-cache-dtype "${KV_DTYPE:-nvfp4}" --attention-config.indexer_kv_dtype "${INDEXER_KV_DTYPE:-fp8}" \
      --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
      --limit-mm-per-prompt "{\"image\": ${IMAGES:-120}}" \
      ${SPEC[@]+"${SPEC[@]}"} \
      ${EXTRA_VLLM_ARGS:-} > /dev/null || exit 1
    echo "$c: GPU $g -> http://127.0.0.1:$((PORT + i))/v1"
    i=$((i + 1))
  done
done

if [ -n "${LB_PORT:-}" ]; then
  LB="$(cd "$(dirname "$0")/../.." && pwd)/output/qwen4_lb"
  mkdir -p "$LB"
  {
    echo "worker_processes 4;"
    echo "events { worker_connections 8192; }"
    echo "http {"
    echo "  access_log off; client_max_body_size 0; client_body_buffer_size 64m;"
    echo "  upstream replicas { least_conn; $(for k in $(seq 0 $((i - 1))); do printf 'server 127.0.0.1:%d max_fails=0; ' $((PORT + k)); done) keepalive 512; }"
    echo "  server {"
    echo "    listen 127.0.0.1:$LB_PORT;"
    echo "    location / {"
    echo "      proxy_pass http://replicas; proxy_http_version 1.1; proxy_set_header Connection \"\";"
    echo "      proxy_buffering off; proxy_next_upstream off;"
    echo "      proxy_connect_timeout 10s; proxy_read_timeout 3600s; proxy_send_timeout 3600s;"
    echo "    }"
    echo "  }"
    echo "}"
  } > "$LB/nginx.conf"
  [ -z "$(docker ps -aq --filter "name=^qwen4-lb\$")" ] || remove qwen4-lb || { echo "qwen4-lb: an old container could not be removed" >&2; exit 1; }
  docker run -d --init --name qwen4-lb --network host -v "$LB/nginx.conf:/etc/nginx/nginx.conf:ro" nginx:alpine > /dev/null || exit 1
  echo "qwen4-lb: http://127.0.0.1:$LB_PORT/v1 -> $i replicas"
fi
