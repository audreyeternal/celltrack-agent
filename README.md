<div align="center">

# Agentic Proofreading for Live-Cell Microscopy Tracking

[![arXiv](https://img.shields.io/badge/arXiv-2612.30657-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.30657)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Benchmark-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/eternalaudrey/CellTrack-Repair-Bench)
[![Qwen3.8 DPO](https://img.shields.io/badge/Hugging%20Face-Qwen3.8--27B--DPO-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/eternalaudrey/CellTrack-Repair-Qwen3.8-27B-DPO)
[![Qwen4 DPO](https://img.shields.io/badge/Hugging%20Face-Qwen4--35B--A3B--DPO-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/eternalaudrey/CellTrack-Repair-Qwen4-35B-A3B-DPO)

**647 repair cases · 881 target errors · 110 held-out movies · 7 microscopy collections**

</div>

## Overview

Standard live-cell tracking separates segmentation from linking, so upstream mask mistakes (merged cells, split fragments, missed detections) cascade into broken tracks and wrong divisions that still need manual proofreading.

We automate this step by mirroring how a human annotator works. Starting from a flagged tracking event, a vision-language agent inspects neighboring frames, zooms into cell boundaries, checks motion and lineage cues, calls SAM 2 to add or refine masks, and applies validated edits to jointly fix segmentation, linking, and division errors.

## Released resources

| Resource | Hugging Face | Description |
| --- | --- | --- |
| **CellTrack Repair Benchmark** | [Dataset and Dataset Viewer](https://huggingface.co/datasets/eternalaudrey/CellTrack-Repair-Bench) | Full movies, initial trackings, reference annotations, repair cases and screening events |
| **Qwen3.8-27B-DPO** (Agent-DPO) | [Model weights](https://huggingface.co/eternalaudrey/CellTrack-Repair-Qwen3.8-27B-DPO) | Merged Safetensors checkpoint, approximately 54.7 GB |
| **Qwen4-35B-A3B-DPO** | [Model weights](https://huggingface.co/eternalaudrey/CellTrack-Repair-Qwen4-35B-A3B-DPO) | Merged mixture-of-experts checkpoint, approximately 113.7 GB |

## Benchmark

The benchmark evaluates repair on 647 cases containing 881 target errors and provides all 110 held-out movies for end-to-end tracking and error-screen evaluation. The five in-distribution collections contain 387 cases. Two zero-shot collections contain 260 cases.

| Collection | Evaluation | Movies | Cases | Targets |
| --- | --- | ---: | ---: | ---: |
| ComplexEye | In-distribution | 3 | 173 | 228 |
| CTC 02 | In-distribution | 10 | 76 | 111 |
| DeepSea | In-distribution | 9 | 52 | 72 |
| DynamicNuclearNet | In-distribution | 34 | 56 | 76 |
| TOIAM | In-distribution | 2 | 30 | 24 |
| *B. subtilis* spores | Zero-shot OOD | 43 | 136 | 206 |
| EpiCure *Drosophila* notum | Zero-shot OOD | 9 | 124 | 164 |
| **Total** | | **110** | **647** | **881** |

The dataset includes 14,991 frames, with full movies distributed as lossless per-movie archives of TIFF images and CTC-format trackings. The Parquet configurations `cases`, `targets`, and `movies` support interactive browsing and programmatic evaluation.

```python
from datasets import load_dataset

benchmark = "eternalaudrey/CellTrack-Repair-Bench"
cases = load_dataset(benchmark, "cases", split="test_id")
movies = load_dataset(benchmark, "movies", split="test_ood")
```

The [dataset card](https://huggingface.co/datasets/eternalaudrey/CellTrack-Repair-Bench) explains the annotation format, coordinate conventions, evaluation splits, and original data sources.

## Results

### Case-level tracking repair

| Model | Target removal ↑ | Clean cases ↑ | Introduced errors ↓ | Edit rejections ↓ | Seconds / case ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B (base) | 46.2% | 34.9% | 309 | 7.4% | 119 |
| Agent-SFT | 57.5% | 47.6% | 307 | 6.4% | 71 |
| **Qwen3.8-27B-DPO (Agent-DPO)** | **64.1%** | **51.9%** | 302 | 8.4% | 87 |
| **Qwen4-35B-A3B-DPO** | **66.4%** | **53.1%** | 321 | 17.2% | 30 |
| GPT-6.2 Sol | 79.5% | 66.0% | 316 | 9.4% | 43 |

A clean case has all target errors removed and no introduced errors. Qwen4-DPO results are calculated over 646 scored cases (880 targets). The other rows cover all 647 cases. Runtime reflects the respective inference and serving configurations.

### Whole-movie evaluation

End-to-end repair over all 110 held-out movies, with two rounds of screening and correction. TRA and CHOTA are averaged over movies.

| Method | Residual tracking errors ↓ | TRA ↑ | CHOTA ↑ |
| --- | ---: | ---: | ---: |
| Initial tracker | 8,823 | 0.8923 | 0.7960 |
| Qwen3.8-27B-DPO | 4,596 | **0.9356** | 0.8960 |
| Qwen4-35B-A3B-DPO | **4,508** | 0.9323 | **0.8997** |

## Quick start

### 1. Install the evaluation dependencies

Use Python 3.11 in a fresh environment. The packages below cover case-level evaluation, dataset browsing, and benchmark downloads. Install GPU inference dependencies separately for your hardware.

```bash
git clone https://github.com/audreyeternal/celltrack-agent.git
cd celltrack-agent

pip install -r requirements.txt
# Or install the harness as an editable package:
pip install -e .
```

### 2. Download the benchmark and a model

```bash
hf download eternalaudrey/CellTrack-Repair-Bench download_benchmark.py \
    --repo-type dataset --local-dir output/hf_download

python output/hf_download/download_benchmark.py --out .

hf download eternalaudrey/CellTrack-Repair-Qwen3.8-27B-DPO \
    --local-dir models/qwen38-dpo
```

To download only the zero-shot spore collection for a quick test, add `--collection bsub` to the benchmark download command. The download script verifies the movie archive checksums and restores the paths expected by the harness.

### 3. Start the model and SAM 2 services

Install a version of [vLLM](https://docs.vllm.ai/) that supports [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). Start the model server in its own GPU environment, adjusting tensor parallelism and context length for your available hardware.

```bash
vllm serve models/qwen38-dpo \
    --served-model-name celltrack-repair \
    --host 127.0.0.1 --port 8069 \
    --dtype bfloat16 --tensor-parallel-size 1 \
    --max-model-len 131072 --limit-mm-per-prompt '{"image": 120}' \
    --reasoning-parser qwen3 --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder
```

Follow the [SAM 2 installation instructions](https://github.com/facebookresearch/sam2#installation) in a compatible PyTorch environment. From the project root, download the SAM 2.1 Hiera Large checkpoint and start the mask-generation service.

```bash
mkdir -p models
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
    -O models/sam2.1_hiera_large.pt

python -m harness.agentic.sam serve --port 8771
```

### 4. Run repair and evaluation

With both services running, return to the evaluation environment and run the agent on the B. subtilis zero-shot case set.

```bash
export HARNESS_SAM_URL=http://127.0.0.1:8771

python scripts/run/agentic_probe.py run \
    --cases work/agentic/v6/ood_bsub/cases.json \
    --out work/agentic/v6/ood_bsub/qwen38_dpo \
    --model celltrack-repair --endpoint http://127.0.0.1:8069/v1 \
    --mode agent --harness 2 --max-calls 16 --workers 4 \
    --effort low --keep-reasoning --temperature 0 \
    --max-tokens 32000 --inline --max-turns 30

python scripts/run/agentic_eval_summary.py \
    --dir work/agentic/v6/ood_bsub --runs qwen38_dpo
```

Add `--limit 1` to smoke-test a single episode before launching the full case set. Runs resume from existing completed trajectories.

<details>
<summary><b>Use the Qwen4-DPO checkpoint</b></summary>

```bash
hf download eternalaudrey/CellTrack-Repair-Qwen4-35B-A3B-DPO \
    --local-dir models/qwen4-dpo
```

The [Qwen4 serving and evaluation recipes](experiments/agentic/qwen4/README.md) describe the compatible vLLM service, the expert-model checkpoint, and whole-movie evaluation. When using that service, specify its served model name and endpoint in the case runner and add `--think-retry 4000` to match the released checkpoint's evaluation protocol.

</details>

## Use as a coding-agent skill

You can also invoke our repair harness directly from a coding agent (such as Claude Code or Codex CLI) using the bundled [`repair-tracking`](.agents/skills/repair-tracking/SKILL.md) skill. The canonical skill lives in `.agents/skills/repair-tracking/` and is symlinked at `.claude/skills/repair-tracking` for automatic discovery.

With a local SAM 2 service running (`HARNESS_SAM_URL=http://127.0.0.1:8771`), ask your coding agent to proofread a CTC-format movie folder using the `repair-tracking` skill, or drive the session CLI directly:

```bash
CLI="python .agents/skills/repair-tracking/scripts/repair_cli.py"
$CLI init --movie <result_dir> --card <card.yaml>
$CLI suspects --movie <result_dir>
$CLI call --movie <result_dir> inspect_frames '{"track_id": 12, "start_frame": 10, "end_frame": 25}'
$CLI close --movie <result_dir>
```

> [!WARNING]
> **Token and quota usage**: Running the harness tools through a general coding agent consumes significantly more input tokens than our dedicated repair loop (roughly **3.6x** more input tokens per case in our [harness ablation](docs/agentic_ablation.md)) because each turn carries the full coding-agent context and image reads. Watch your API quota carefully on long movies, and prefer the dedicated harness runner (`scripts/run/agentic_probe.py` or `experiments/agentic/whole_movie_all.py`) with a local open-weight model for batch processing.

## Reproducing the experiments

The repository includes case construction, screener and whole-movie evaluation, SFT and preference training, and the harness ablations. All shell recipes read environment variables (`PYTHON_BIN`, `GPUS`, `TP`, `WORKERS`, `HARNESS_SAM_URL`) so they can be adapted to single-GPU or multi-GPU machines.

| Task | Entry point |
| --- | --- |
| Run case-level repair | [`scripts/run/agentic_probe.py`](scripts/run/agentic_probe.py) |
| Summarize case-level runs | [`scripts/run/agentic_eval_summary.py`](scripts/run/agentic_eval_summary.py) |
| Whole-movie repair | [`experiments/agentic/whole_movie_all.py`](experiments/agentic/whole_movie_all.py) |
| Whole-movie scoring | [`experiments/agentic/whole_movie_eval.py`](experiments/agentic/whole_movie_eval.py) |
| Error-screen evaluation | [`experiments/agentic/screener_eval.py`](experiments/agentic/screener_eval.py) |
| Paper experiment recipes | [`experiments/agentic/`](experiments/agentic/README.md) |

`harness/agentic/` contains the interactive repair environment and `scripts/` contains the data, screening, repair, training, and evaluation tools. Dataset configurations and policies are in `cards/` and `policies/`. Downloaded and generated artifacts are stored in the local `data/`, `models/`, `work/`, and `output/` directories.

## Documentation

- [Running guide](docs/running.md)
- [Tracking errors and scoring](docs/method.md)
- [Benchmark and experiment recipes](experiments/agentic/README.md)
- [Harness ablations](docs/agentic_ablation.md)
- [Qwen4 training and evaluation](experiments/agentic/qwen4/README.md)
- [Repository reference](docs/reference.md)

## Licensing

The source code in this repository is released under the [MIT License](LICENSE). The released model weights follow the Apache 2.0 licenses of their base models. The new benchmark case indices and error annotations are distributed under CC BY 4.0. Source movies and reference annotations retain their respective collection terms. See the [dataset licensing and attribution details](https://huggingface.co/datasets/eternalaudrey/CellTrack-Repair-Bench/blob/main/LICENSES.md).
