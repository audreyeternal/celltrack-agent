"""Compose the answer chains of event runs into one tracking (harness.merge) and count its errors by cause against the
reference (harness.eval.taxonomy), next to the tracker's, over a stretch of frames.

  python scripts/run/compose.py --frames 0 437 --card cards/complexeye/01_A1c.yaml --policy <policy> --runs work/runs/<run> \
      --save work/composed/<name> --tax work/taxonomy/<name>.json

--baseline composes no answers (the tracker's own tracking, which must score as the tracker does). The report also says
how faithfully the composition keeps each chain's own labels (fidelity: 0 = every chain's answer kept as it is).
--save <dir> writes the composed tracking in CTC layout; --tax writes its errors by cause as scripts/eval/error_taxonomy.py
--out does. --reseg redraws boxed cells with SAM2 (harness.reseg); --oracle_boxes odd|context gives the answers the
reference's boxes first (an upper bound for drawn boxes).
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness import config as cfg  # noqa: E402
from harness.eval.compose import compose  # noqa: E402


def main():
    cfg.use_argv()
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, nargs=2, required=True)
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", type=Path)
    p.add_argument("--reseg", action="store_true", help="redraw the cells answers drew boxes around with SAM2 (one frame at a time)")
    p.add_argument("--oracle_boxes", choices=["odd", "context"], help="boxes from the reference: where tokens cannot draw a cell, + look-only frames")
    p.add_argument("--save", type=Path, help="write the composed tracking here in CTC layout (SEG/, TRA/man_track.txt)")
    p.add_argument("--chains", action="store_true", help=argparse.SUPPRESS)  # whole chains are always composed now
    p.add_argument("--tax", type=Path, help="write the composed tracking's errors by cause here (scripts/eval/error_taxonomy.py --out format)")
    compose(p.parse_args())


if __name__ == "__main__":
    main()
