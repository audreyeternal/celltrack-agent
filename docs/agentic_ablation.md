# Harness ablations

This note summarizes two ablation studies with the model held fixed inside each comparison:

1. **General coding harness comparison**: comparing our interactive repair harness against a general-purpose coding agent (Codex CLI) given either raw TIFF files and a task specification (`raw`) or our tools packaged as a CLI skill (`skill`).
2. **Full-benchmark leave-one-out tool ablation**: dropping one evidence tool at a time across all 647 benchmark cases (881 target errors across all 7 collections) using Agent-DPO (`Qwen3.8-27B-DPO`).

## 1. Comparison against a general coding harness

Runner: `scripts/run/agentic_codex.py` and `experiments/agentic/harness_cmp.sh`. Evaluated with DeepSeek V4.1 Flash on a stratified 40-case subset (23 in-distribution + 17 *B. subtilis*, 54 targets) with a 20-minute per-episode limit.

| Harness | Targets removed | Clean cases | Introduced errors | Calls / commands | Input tokens | Seconds / case | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Our harness | **35/54 (64.8%)** | **21/40 (52.5%)** | 15 | 9.1 | 209k | 160 | 0 |
| Codex CLI (tools as skill) | 27/54 (50.0%) | 19/40 (47.5%) | 15 | 10.2 | 748k | 265 | 5 |
| Codex CLI (raw files) | 20/54 (37.0%) | 17/40 (42.5%) | 6 | 55.8 | 1836k | 914 | 22 |

Takeaways:
- On raw files, over half of episodes hit the 20-minute timeout writing custom image-analysis code from scratch, using nearly 9x more input tokens and 6x longer runtime for roughly half the target removal.
- Wrapping our tools as a CLI skill narrows the gap but still removes fewer targets at 3.6x higher token cost, highlighting the value of the integrated loop (prefetched track context, inline visual tool responses, and enforced call budgets).

## 2. Full-benchmark leave-one-out tool ablation (647 cases, 881 targets)

Recipe: `experiments/agentic/ablation_tools_full.sh`. All variants completed 647/647 episodes with Agent-DPO (`Qwen3.8-27B-DPO`) using the standard protocol (low reasoning effort, reasoning retained, temperature 0, 16-call budget).

| Variant | Target removal | Clean cases | Introduced errors | Calls | Input tokens | Edit rejections | Seconds / case | Paired clean (variant : full) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full harness | 565/881 (64.1%) | 336/647 (51.9%) | 302 | 4.65 | 84.9k | 8.4% | 87 | |
| `none` (edit + finish only) | 403/881 (45.7%) | 206/647 (31.8%) | 299 | 0.95 | 13.8k | 9.9% | 46 | 21 : 151 (-130) |
| `no_run_sam` | 486/881 (55.2%) | 211/647 (32.6%) | 377 | 3.21 | 53.5k | 8.8% | 78 | 15 : 140 (-125) |
| `no_inspect_motion` | 554/881 (62.9%) | 316/647 (48.8%) | 338 | 4.57 | 82.3k | 7.7% | 92 | 32 : 52 (-20) |
| `no_zoom_in` | 548/881 (62.2%) | 318/647 (49.1%) | 362 | 4.54 | 83.0k | 7.4% | 95 | 28 : 46 (-18) |
| `no_inspect_lineage` | 572/881 (64.9%) | 333/647 (51.5%) | 339 | 4.66 | 85.5k | 8.8% | 94 | 33 : 36 (-3) |
| `no_inspect_frames` | 580/881 (65.8%) | 338/647 (52.2%) | 315 | 5.57 | 81.4k | 7.8% | 96 | 45 : 43 (+2) |

Key observations:
- **`run_sam` is essential for mask creation**: removing it drops clean cases from 51.9% to 32.6% (`miss` removal collapses from 53.6% to 1.8%, and OOD clean rate halves from 41.5% to 20.0%) while raising introduced errors by +75.
- **`inspect_motion` and `zoom_in` prevent false edits**: removing either increases introduced errors (+36 and +60) and lowers clean cases on wrong links, merges, and false divisions.
- **`inspect_lineage` supports division repair**: removing it raises introduced errors (+37) and reduces false-division removal (75.3% to 69.9%).
- **Tool substitution**: without `inspect_frames`, the agent compensates by calling `zoom_in` nearly 6x more often (0.40 to 2.36 calls/case), raising total calls by 20% and runtime from 87s to 96s.
