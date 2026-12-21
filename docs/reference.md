# Repository reference

## Code and configuration

| Path | Purpose |
| --- | --- |
| `harness/agentic/` | Agent loop, evidence tools, validated state edits, SAM 2 client/server, SFT/GRPO helpers, and scoring |
| `harness/eval/` | Tracking error taxonomy, composition, reference evaluation, and CTC scoring utilities |
| `harness/annotate/` | Local web annotation and inspection server |
| `harness/rl/` | Reward functions for trajectory scoring |
| `scripts/run/` | Repair case construction, episode runners, evaluation summaries, HTML episode viewers, and whole-movie composition |
| `scripts/ctc/` | CTC endpoint extraction, division screening, and scoring |
| `scripts/screen/` | Learned endpoint and break detectors |
| `scripts/eval/` | CTC/MOT metrics (`ctc_metrics.py`), error taxonomy CLI, and KIT-GE baseline wrapper (`kitge/`) |
| `scripts/data/` | Movie import, Cellpose-SAM segmentation/fine-tuning, and Trackastra linking utilities |
| `scripts/train/` | Trajectory curation, DPO pair building, model serving (`serve_qwen38.sh`, `serve_qwen4.sh`), SFT/DPO/GRPO launchers, and LoRA merge tools |
| `experiments/agentic/` | Benchmark evaluation, whole-movie drivers, screener evaluation, ablations, and collection split metadata (`collection_config/`) |
| `cards/` | Dataset metadata cards for the seven benchmark collections (`complexeye`, `ctc`, `allsets_v1`, `agentic`, `ood_bsub`, `ood_epicure`) |
| `policies/` | Event-selection and repair composition configurations |
| `.agents/skills/repair-tracking/` | Coding-agent skill (`SKILL.md` and `repair_cli.py`, symlinked at `.claude/skills/repair-tracking`) |

## Runtime directories (git-ignored)

When you download the benchmark and models or run evaluations, artifacts are stored locally in:

| Path | Contents |
| --- | --- |
| `data/` | Downloaded movies, reference annotations, segmentation masks, and initial trackings |
| `work/` | Benchmark case indices, screener models, episode trajectories, and composed whole-movie trackings |
| `models/` | Downloaded model weights (Qwen3.8-27B-DPO, Qwen4-35B-A3B-DPO, SAM 2.1 checkpoint) |
| `output/` | Training checkpoints, logs, and temporary files |

See [running](running.md) and [experiments/agentic/README.md](../experiments/agentic/README.md) for usage examples.
