"""Whole-field errors of a tracking against the reference, by cause (harness.eval.taxonomy): segmentation errors
(merge, split, miss, artifact) and linking errors (break, wrong link), as events with their length in frames.

  python scripts/eval/error_taxonomy.py --card cards/complexeye/01_A1c.yaml [--seg <dir with man_seg###.tif>] [--out result.json]

Without --seg it scores the card's tracker output (data/complexeye/<sequence>_GT/SEG); --seg takes any tracking in
CTC layout, e.g. a composed run in work/composed/<name>/SEG. --out writes every event.
"""
import argparse, json, sys
from pathlib import Path
import tifffile
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import config as cfg
from harness.eval import taxonomy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--card", type=Path, default=ROOT / "cards/complexeye/04_G8z.yaml")
    p.add_argument("--seg", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--workers", type=int, default=16, help="processes reading and matching frames")
    a = p.parse_args()
    cfg.use(a.card, ROOT / "policies/default.yaml")
    card = cfg.card()
    ref_dir = card.gt(card.reference) / "SEG"
    seg_dir = a.seg or card.gt() / "SEG"
    n = len(list(ref_dir.glob("man_seg*.tif")))
    ref_par = taxonomy.parents(ref_dir.parent / "TRA" / "man_track.txt")
    trk_par = taxonomy.parents(seg_dir.parent / "TRA" / "man_track.txt")
    res = taxonomy.classify_dirs(seg_dir, ref_dir, n, ref_par, trk_par, a.workers)
    s = taxonomy.summary(res)
    print(json.dumps({"sequence": card.sequence, "tracking": str(seg_dir), **s}, indent=1))
    if a.out:
        a.out.write_text(json.dumps({"summary": s, **res}, default=list))


if __name__ == "__main__":
    main()
