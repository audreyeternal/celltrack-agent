# Agentic repair experiments

The benchmark evaluates 647 repair cases (881 target errors) and all 110 held-out movies across seven microscopy collections. Run the commands below from the repository root. For model serving and environment setup, see [running](../../docs/running.md).

## Benchmark and reproduction recipes

| Task | Recipe | Output |
| --- | --- | --- |
| In-distribution case evaluation | `eval_id.sh` | `work/agentic/eval2/`, `work/agentic/v6/test/` |
| Zero-shot *B. subtilis* evaluation | `eval_ood_bsub.sh` | `work/agentic/v6/ood_bsub/` |
| Zero-shot EpiCure evaluation | `eval_ood_epicure.sh` | `work/agentic/v6/ood_epicure/` |
| Summarize pooled case results | `paper_numbers.py` | stdout or `--json` |
| Whole-movie repair (Round 1 + Round 2) | `whole_movie_all.py` | `work/agentic/compose/` |
| Whole-movie metrics (CTC + taxonomy) | `whole_movie_eval.py` | `work/agentic/v6/whole_movie_eval.{json,md}` |
| Error-screen evaluation | `screener_eval.py` | `work/agentic/v6/screener_eval.{json,md}` |
| Full 647-case tool ablation | `ablation_tools_full.sh`, `ablation_report.py` | `work/agentic/v6/ablation_full/` |
| Coding-harness comparison | `harness_cmp.sh`, `ablation_report.py` | `work/agentic/v6/harness_cmp/` |
| KIT-GE non-agentic baseline | `kitge_baseline.sh`, `baseline_cases.py` | `work/agentic/v6/baselines/` |

## Additional resources

- Collection split and biological metadata live in `collection_config/`.
- Shared CTC utilities are in `scripts/ctc/`, and the KIT-GE wrapper is in `scripts/eval/kitge/`.
- Training and serving helpers for SFT, DPO, GRPO, and LoRA merging are in `scripts/train/`.
- Qwen4-35B-A3B serving, evaluation, and whole-movie scripts are in [`qwen4/`](qwen4/README.md).
- Detailed ablation numbers are summarized in [harness ablations](../../docs/agentic_ablation.md).
