#!/bin/bash
# LoRA SFT of Qwen4-35B-A3B on agentic rows using ms-swift (requires a transformers/ms-swift env supporting qwen4_moe).
#
# Usage:
#   scripts/train/sft_agentic_qwen4.sh <model_dir> <data_dir> <output_dir> [epochs]
#
# Environment overrides:
#   SWIFT_BIN (swift), CUDA_VISIBLE_DEVICES (0,1,2,3,4,5,6,7), LR (1e-4), LORA_RANK (32),
#   LORA_ALPHA (64), MAX_LENGTH (40000), GRAD_ACC (2), MASTER_PORT (29500), SFT_EXTRA
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MODEL="${1:?model_dir}"
DATA="${2:?data_dir}"
OUT="${3:?output_dir}"
EPOCHS="${4:-2}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)}"
export MASTER_PORT="${MASTER_PORT:-29500}"

exec "$SWIFT_BIN" sft \
    --model "$MODEL" --model_type qwen4_moe --template qwen4_moe \
    --dataset "$DATA/train.jsonl" --val_dataset "$DATA/val.jsonl" \
    --load_from_cache_file false \
    --enable_thinking false \
    --torch_dtype bfloat16 \
    --tuner_type lora --lora_rank "${LORA_RANK:-32}" --lora_alpha "${LORA_ALPHA:-64}" --target_modules all-linear \
    --num_train_epochs "$EPOCHS" \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "${GRAD_ACC:-2}" \
    --learning_rate "${LR:-1e-4}" --warmup_ratio 0.05 --lr_scheduler_type cosine \
    --max_length "${MAX_LENGTH:-40000}" --truncation_strategy delete \
    --gradient_checkpointing true --vit_gradient_checkpointing true \
    --ddp_find_unused_parameters false \
    --eval_strategy epoch --save_strategy epoch --save_total_limit 2 --logging_steps 2 \
    --dataloader_num_workers 2 --dataset_num_proc 8 \
    --output_dir "$OUT" --report_to tensorboard \
    ${SFT_EXTRA:-}
