# Running guide

This guide covers starting the local model and SAM 2 services, evaluating a model on benchmark case sets, running whole-movie proofreading, and launching SFT or DPO training.

## 1. Start the SAM 2 service

Install [SAM 2](https://github.com/facebookresearch/sam2#installation) in a PyTorch environment, download the SAM 2.1 Hiera Large checkpoint into `models/sam2.1_hiera_large.pt`, and start one or more local HTTP services:

```bash
CUDA_VISIBLE_DEVICES=0 python -m harness.agentic.sam serve --port 8771
```

For multi-GPU throughput, start additional services on consecutive ports (each uses roughly 5 GB of GPU memory) and list them in `HARNESS_SAM_URL`:

```bash
export HARNESS_SAM_URL=http://127.0.0.1:8771,http://127.0.0.1:8772
```

All shell recipes source `scripts/run/sam_env.sh`, which respects any pre-set `HARNESS_SAM_URL` and defaults to `http://127.0.0.1:8771`.

## 2. Serve a model

### Qwen3.8-27B (base or Agent-DPO)

```bash
TP=1 GPU_UTIL=0.8 scripts/train/serve_qwen38.sh models/qwen38-dpo 0 8069
```

Pass multiple GPU indices (for example `0,1,2,3`) with `TP=1` to run one data-parallel replica per GPU behind port `8069`, or set `TP=2` to shard one replica across two GPUs. Override `VLLM_BIN` if `vllm` is not on your `PATH`.

### Qwen4-35B-A3B (base or Qwen4-DPO)

Qwen4 uses the official vLLM Docker image via `scripts/train/serve_qwen4.sh` (one container per GPU):

```bash
MODEL=models/qwen4-dpo scripts/train/serve_qwen4.sh 0 8014
# Stop all started containers when finished:
scripts/train/serve_qwen4.sh stop
```

## 3. Run case-level evaluation

The standard evaluation protocol uses low reasoning effort with multi-turn reasoning preserved, temperature `0`, and a 16-call tool budget:

```bash
export HARNESS_SAM_URL=http://127.0.0.1:8771

python scripts/run/agentic_probe.py run \
    --cases work/agentic/v6/ood_bsub/cases.json \
    --out work/agentic/v6/ood_bsub/agent_dpo_low_keep \
    --model qwen3.8-27b --endpoint http://127.0.0.1:8069/v1 \
    --mode agent --harness 2 --max-calls 16 --workers 8 \
    --effort low --keep-reasoning --temperature 0 \
    --max-tokens 32000 --inline --max-turns 30
```

Notes:
- Add `--limit 1` for a single-case smoke test.
- Runs are automatically resumable: cases with an existing `trajectory.json` are skipped.
- Use `--no-thinking` instead of `--effort low --keep-reasoning` to evaluate with reasoning disabled.
- For Qwen4 checkpoints, add `--think-retry 4000` to match the released evaluation protocol.

Ready-to-run shell recipes are provided for all splits:
- In-distribution (ComplexEye + CTC 02 / DeepSea / DNN / TOIAM): `experiments/agentic/eval_id.sh`
- Zero-shot *B. subtilis*: `experiments/agentic/eval_ood_bsub.sh`
- Zero-shot EpiCure: `experiments/agentic/eval_ood_epicure.sh`
- Qwen4 across ID and OOD splits: `experiments/agentic/qwen4/eval_qwen4.sh`

## 4. Inspect and summarize results

```bash
# Side-by-side summary for a single split
python scripts/run/agentic_eval_summary.py \
    --dir work/agentic/v6/ood_bsub --runs agent_dpo_low_keep

# HTML episode viewer for visual inspection
python scripts/run/agentic_page.py --dir work/agentic/v6/ood_bsub/agent_dpo_low_keep

# Pooled tables across all 647 benchmark cases
python experiments/agentic/paper_numbers.py
```

## 5. Run whole-movie proofreading

To run two-round end-to-end screening, repair, and composition across the held-out movies:

```bash
python experiments/agentic/whole_movie_all.py \
    --collections ComplexEye EpiCure DeepSea CTC02 DNN Bsub TOIAM \
    --name agent_dpo --model qwen3.8-27b \
    --endpoint http://127.0.0.1:8069/v1 --max-total-workers 16
```

Score the composed CTC trackings with official CTC/MOT metrics and event-level error taxonomy:

```bash
python experiments/agentic/whole_movie_eval.py \
    --methods tracker run:agent_dpo run:agent_dpo_r2pair \
    --json work/agentic/v6/whole_movie_eval.json \
    --md work/agentic/v6/whole_movie_eval.md
```

## 6. Post-training (SFT, DPO, and LoRA merge)

Training scripts use [ms-swift](https://github.com/modelscope/ms-swift) and accept environment overrides (`SWIFT_BIN`, `CUDA_VISIBLE_DEVICES`, `LR`, `MAX_LENGTH`, `GRAD_ACC`):

```bash
# Curate trajectories and build preference pairs
python scripts/train/agentic_curate.py --help
python scripts/train/agentic_pairs.py --help

# Qwen3.8 SFT, DPO, and merge
scripts/train/sft_agentic.sh Qwen/Qwen3.8-27B qwen3_8 <sft_data_dir> <sft_out_dir> 2
scripts/train/merge_lora.sh <sft_ckpt> models/agent-sft
scripts/train/dpo_agentic.sh models/agent-sft qwen3_8 <pairs_dir> <dpo_out_dir> 1
scripts/train/merge_lora.sh <dpo_ckpt> models/agent-dpo

# Qwen4 SFT, DPO, and merge (restores MTP head and tokenizer files for vLLM)
scripts/train/sft_agentic_qwen4.sh Qwen/Qwen4-35B-A3B <sft_data_dir> <sft_out_dir> 2
scripts/train/dpo_agentic_qwen4.sh <sft_merged_dir> <pairs_dir> <dpo_out_dir> 1
scripts/train/merge_lora_qwen4.sh <dpo_ckpt> models/qwen4-dpo
```
