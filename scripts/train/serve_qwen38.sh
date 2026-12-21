#!/bin/bash
# Serve Qwen3.8-27B (or a merged fine-tune) with vLLM for the agentic repair harness.
#
# Usage:
#   scripts/train/serve_qwen38.sh [model_dir_or_hf_id] [gpus] [port]
#
# Environment overrides:
#   VLLM_BIN (vllm), SERVED_MODEL_NAME (qwen3.8-27b), TP (GPUs per replica; default all),
#   GPU_UTIL (0.8), MAX_LEN (131072), IMAGES (120), MAX_SEQS (8), EXTRA_VLLM_ARGS
set -euo pipefail

MODEL="${1:-Qwen/Qwen3.8-27B}"
GPUS="${2:-0}"
PORT="${3:-8069}"
NG="$(echo "$GPUS" | tr ',' '\n' | wc -l)"
TP="${TP:-$NG}"
DP="$((NG / TP))"
VLLM_BIN="${VLLM_BIN:-vllm}"

CUDA_VISIBLE_DEVICES="$GPUS" exec "$VLLM_BIN" serve "$MODEL" \
  --served-model-name "${SERVED_MODEL_NAME:-qwen3.8-27b}" --port "$PORT" --host 127.0.0.1 \
  --tensor-parallel-size "$TP" --data-parallel-size "$DP" --dtype bfloat16 \
  --max-model-len "${MAX_LEN:-131072}" --gpu-memory-utilization "${GPU_UTIL:-0.8}" \
  --limit-mm-per-prompt "{\"image\": ${IMAGES:-120}}" --max-num-seqs "${MAX_SEQS:-8}" \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --mm-processor-cache-gb 0 ${EXTRA_VLLM_ARGS:-}
