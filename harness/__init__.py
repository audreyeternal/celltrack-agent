"""Tracking-repair harness: a model reviews flagged regions of a cell tracking and corrects them.

Layers (see the design doc https://claude.ai/artifact/F54vuNVY3YPZx4ijsYN5S2):
  L0 generic core   data, events, render, prompt, model, answer, chain, merge, reseg (event level; the link-level
                    harness of October 2026 was removed with legacy/ on 2026-11-09)
  L1 dataset card   facts about a dataset (measured, or filled in by a person)
  L2 policy         every tunable choice, in units of the card
  L3 evaluation     harness.eval: scoring against a hand-corrected reference; nothing tuned writes here
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
