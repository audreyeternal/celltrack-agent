# Qwen4-35B-A3B recipes

Qwen4-35B-A3B uses the same repair harness and benchmark collections as Qwen3.8-27B. Download the released merged checkpoint to `models/qwen4-dpo`:

```bash
hf download eternalaudrey/CellTrack-Repair-Qwen4-35B-A3B-DPO --local-dir models/qwen4-dpo
```

All commands below run from the repository root.

| Task | Recipe |
| --- | --- |
| Serve via vLLM Docker image | `scripts/train/serve_qwen4.sh` |
| Case-level benchmark evaluation | `experiments/agentic/qwen4/eval_qwen4.sh` |
| Whole-movie repair (110 movies) | `experiments/agentic/qwen4/qwen4_whole_movie.sh` |
| SFT / DPO / LoRA merge | `scripts/train/sft_agentic_qwen4.sh`, `dpo_agentic_qwen4.sh`, `merge_lora_qwen4.sh` |
| Preference pair checks and mixing | `qwen4_check_pairs.py`, `qwen4_mix_pairs.py` |

## Example: case-level evaluation

Start a SAM 2 service (`python -m harness.agentic.sam serve --port 8771`), then run:

```bash
MODEL=models/qwen4-dpo GPUS="0" OOD=1 PROBE_EXTRA="--think-retry 4000" \
    bash experiments/agentic/qwen4/eval_qwen4.sh qwen4_dpo
```

## Example: whole-movie repair

```bash
MODEL=models/qwen4-dpo GPUS="0,1,2,3" WORKERS=64 \
    bash experiments/agentic/qwen4/qwen4_whole_movie.sh qwen4_dpo
```

Set `COLLECTIONS="Bsub"` to run on a single collection first. Outputs are saved under `work/agentic/compose/<movie>_<run_name>[_r2pair]` and scored into `work/agentic/v6/whole_movie_eval_<run_name>.{json,md}`.
