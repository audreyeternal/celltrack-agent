#!/bin/bash
# Merge a LoRA checkpoint into a full bf16 model directory for vLLM serving or a subsequent training stage.
#
# Usage:
#   scripts/train/merge_lora.sh <adapter_ckpt_dir> <out_dir>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

SWIFT_BIN="${SWIFT_BIN:-swift}"
ADAPTER="${1:?adapter_ckpt_dir}"
OUT="${2:?out_dir}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" "$SWIFT_BIN" export \
    --adapters "$ADAPTER" --merge_lora true --output_dir "$OUT" --safe_serialization true
