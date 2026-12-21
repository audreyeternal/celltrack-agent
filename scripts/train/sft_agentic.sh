#!/bin/bash
# LoRA SFT of a Qwen3.5 / Qwen3.8 vision-language model on agentic trajectories
# (harness.agentic.sft: multi-turn tool calls with inline images) using ms-swift.
#
# Usage:
#   scripts/train/sft_agentic.sh <model_dir> <template: qwen3_8 | qwen3_5> <data_dir> <output_dir> [epochs]
#
# Environment overrides:
#   SWIFT_BIN (swift), CUDA_VISIBLE_DEVICES (0,1,2,3,4,5,6,7), LR (1e-4), LORA_RANK (32),
#   LORA_ALPHA (64), MAX_LENGTH (32000), GRAD_ACC (2), MASTER_PORT (29500), SFT_EXTRA
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MODEL="${1:?model_dir}"
TEMPLATE="${2:?template}"
DATA="${3:?data_dir}"
OUT="${4:?output_dir}"
EPOCHS="${5:-2}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)}"
export MASTER_PORT="${MASTER_PORT:-29500}"

exec "$SWIFT_BIN" sft \
    --model "$MODEL" --model_type qwen3_5 --template "$TEMPLATE" \
    --dataset "$DATA/train.jsonl" --val_dataset "$DATA/val.jsonl" \
    --load_from_cache_file false \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --torch_dtype bfloat16 --attn_impl sdpa \
    --tuner_type lora --lora_rank "${LORA_RANK:-32}" --lora_alpha "${LORA_ALPHA:-64}" --target_modules all-linear \
    --num_train_epochs "$EPOCHS" \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "${GRAD_ACC:-2}" \
    --learning_rate "${LR:-1e-4}" --warmup_ratio 0.05 --lr_scheduler_type cosine \
    --max_length "${MAX_LENGTH:-32000}" --truncation_strategy delete \
    --gradient_checkpointing true --vit_gradient_checkpointing true \
    --use_liger_kernel true \
    --ddp_find_unused_parameters false \
    --eval_strategy epoch --save_strategy epoch --save_total_limit 2 --logging_steps 2 \
    --dataloader_num_workers 2 --dataset_num_proc 8 \
    --output_dir "$OUT" --report_to tensorboard \
    ${SFT_EXTRA:-}
