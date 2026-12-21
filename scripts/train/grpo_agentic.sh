#!/bin/bash
# Multi-turn GRPO of a Qwen3.5 / Qwen3.8 student in the agentic harness using ms-swift and colocated vLLM.
# Environment and reward are implemented in harness/agentic/grpo.py; rows come from scripts/train/agentic_grpo_data.py.
#
# Usage:
#   scripts/train/grpo_agentic.sh <model_dir> <template: qwen3_8 | qwen3_5> <data_dir> <output_dir>
#
# Environment overrides:
#   SWIFT_BIN (swift), CUDA_VISIBLE_DEVICES (0,1,2,3,4,5,6,7), MASTER_PORT (29600),
#   NGEN (4), BS (1), GRAD_ACC (8), LR (1e-5), BETA (0.04), MAX_STEPS (60), MAX_TURNS (10),
#   MAX_COMPLETION (1536), VLLM_UTIL (0.35), SAVE_STEPS (10), MAX_LENGTH (65536),
#   HARNESS_GRPO_OUT (<output_dir>/roll), GRPO_EXTRA
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
. scripts/run/sam_env.sh

MODEL="${1:?model_dir}"
TEMPLATE="${2:?template}"
DATA="${3:?data_dir}"
OUT="${4:?output_dir}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)}"
export MASTER_PORT="${MASTER_PORT:-29600}"
export HARNESS_GRPO_OUT="${HARNESS_GRPO_OUT:-$OUT/roll}"
mkdir -p "$HARNESS_GRPO_OUT"

exec "$SWIFT_BIN" rlhf --rlhf_type grpo \
    --model "$MODEL" --model_type qwen3_5 --template "$TEMPLATE" \
    --dataset "$DATA/train.jsonl" --load_from_cache_file false --dataset_shuffle true \
    --external_plugins harness/agentic/grpo.py --multi_turn_scheduler agentic_harness --use_gym_env true \
    --max_turns "${MAX_TURNS:-10}" --completion_length_limit_scope per_round --max_completion_length "${MAX_COMPLETION:-1536}" \
    --add_non_thinking_prefix true --enable_thinking false \
    --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization "${VLLM_UTIL:-0.35}" \
    --vllm_max_model_len "${MAX_LENGTH:-65536}" --vllm_limit_mm_per_prompt '{"image": 120}' --sleep_level 1 \
    --torch_dtype bfloat16 --attn_impl sdpa \
    --tuner_type lora --lora_rank "${LORA_RANK:-32}" --lora_alpha "${LORA_ALPHA:-64}" --target_modules all-linear \
    --num_generations "${NGEN:-4}" --per_device_train_batch_size "${BS:-1}" --gradient_accumulation_steps "${GRAD_ACC:-8}" \
    --temperature 1.0 --beta "${BETA:-0.04}" --learning_rate "${LR:-1e-5}" --warmup_ratio 0.05 \
    --num_train_epochs 1 --max_steps "${MAX_STEPS:-60}" --max_length "${MAX_LENGTH:-65536}" --truncation_strategy delete \
    --gradient_checkpointing true --vit_gradient_checkpointing true --use_liger_kernel true \
    --log_completions true --logging_steps 1 --save_steps "${SAVE_STEPS:-10}" --save_total_limit 6 \
    --dataloader_num_workers 2 --dataset_num_proc 4 \
    --output_dir "$OUT" --report_to tensorboard \
    ${GRPO_EXTRA:-}
