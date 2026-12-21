#!/bin/bash
# Trajectory-level LoRA DPO of Qwen4-35B-A3B on agentic preference pairs using ms-swift.
# Uses scripts/train/dpo_qwen4_split.py to run chosen and rejected trajectories in two forward passes.
#
# Usage:
#   scripts/train/dpo_agentic_qwen4.sh <model_dir> <pairs_dir> <output_dir> [epochs]
#
# Environment overrides:
#   SWIFT_BIN (swift), CUDA_VISIBLE_DEVICES (0,1,2,3,4,5,6,7), LR (5e-5), BETA (0.1), RPO_ALPHA (0.2),
#   LORA_RANK (32), LORA_ALPHA (64), MAX_LENGTH (32000), GRAD_ACC (2), MASTER_PORT (29520),
#   SAVE_STRATEGY (epoch), SAVE_STEPS, SAVE_LIMIT (1), DPO_EXTRA
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MODEL="${1:?model_dir}"
DATA="${2:?pairs_dir}"
OUT="${3:?output_dir}"
EPOCHS="${4:-1}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)}"
export MASTER_PORT="${MASTER_PORT:-29520}"

exec "$SWIFT_BIN" rlhf --rlhf_type dpo \
    --model "$MODEL" --model_type qwen4_moe --template qwen4_moe \
    --dataset "$DATA/train.jsonl" --val_dataset "$DATA/val.jsonl" \
    --load_from_cache_file false \
    --enable_thinking false --loss_scale default \
    --custom_register_path scripts/train/dpo_qwen4_split.py \
    --torch_dtype bfloat16 \
    --tuner_type lora --lora_rank "${LORA_RANK:-32}" --lora_alpha "${LORA_ALPHA:-64}" --target_modules all-linear \
    --beta "${BETA:-0.1}" --rpo_alpha "${RPO_ALPHA:-0.2}" \
    --num_train_epochs "$EPOCHS" \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "${GRAD_ACC:-2}" \
    --learning_rate "${LR:-5e-5}" --warmup_ratio 0.05 --lr_scheduler_type cosine \
    --max_length "${MAX_LENGTH:-32000}" --truncation_strategy delete \
    --gradient_checkpointing true --vit_gradient_checkpointing true \
    --ddp_find_unused_parameters false \
    --eval_strategy "${SAVE_STRATEGY:-epoch}" --save_strategy "${SAVE_STRATEGY:-epoch}" \
    ${SAVE_STEPS:+--eval_steps "$SAVE_STEPS" --save_steps "$SAVE_STEPS"} \
    --save_total_limit "${SAVE_LIMIT:-1}" --logging_steps 2 \
    --dataloader_num_workers 2 --dataset_num_proc 8 \
    --output_dir "$OUT" --report_to tensorboard \
    ${DPO_EXTRA:-}
