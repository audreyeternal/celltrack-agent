"""Where each error of the tracker is, per frame: the labels of the endpoint screen (scripts/screen/break_detector.py,
scripts/screen/endpoint_detector.py) and what scripts/screen/detector_eval.py scores alarms against.

  python scripts/screen/error_points.py --card cards/complexeye/<well>.yaml --tax work/taxonomy/<well>_tracker.json \
      --out work/screen/error_points/<well>.parquet

From the errors by cause (scripts/eval/error_taxonomy.py --out): a merge, split or miss at its reference cell(s), an
artifact at its tracker mask, a break or wrong link at its reference cell in the frames on both sides of the gap. ev
numbers the errors (seg errors, then linking errors, in the taxonomy result's order), so detector_eval.py can count them.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd, tifffile
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def points(a):
    from harness import config as cfg
    from harness.eval.taxonomy import _objects
    cfg.use(a.card, ROOT / "policies/default.yaml"); card = cfg.card()
    res = json.loads(a.tax.read_text())
    need_r, need_t = defaultdict(set), defaultdict(set)      # frame -> ids whose centroid is needed
    for kind, key, f0, f1 in res["seg"]:
        for f in range(f0, f1 + 1):
            if kind == "artifact": need_t[f].add(key)
            else: need_r[f].update(key if isinstance(key, list) else [key])
    for kind, r, f1, f2, *_ in res["link"]:
        need_r[f1].add(r); need_r[f2].add(r)
    cen_r, cen_t = {}, {}
    for f in sorted(set(need_r) | set(need_t)):
        if need_r[f]:
            o = _objects(tifffile.imread(card.gt(card.reference) / "SEG" / f"man_seg{f:03d}.tif"))
            cen_r.update({(f, i): o[i][:2] for i in need_r[f] if i in o})
        if need_t[f]:
            o = _objects(tifffile.imread(card.gt() / "SEG" / f"man_seg{f:03d}.tif"))
            cen_t.update({(f, i): o[i][:2] for i in need_t[f] if i in o})
    rows = []   # ev: the error's index, seg errors first, then linking errors, in the taxonomy result's order
    for ev, (kind, key, f0, f1) in enumerate(res["seg"]):
        for f in range(f0, f1 + 1):
            ids = [key] if not isinstance(key, list) else key
            for i in ids:
                c = (cen_t if kind == "artifact" else cen_r).get((f, i))
                if c is not None: rows.append((ev, f, c[0], c[1], kind))
    for ev, (kind, r, f1, f2, *_) in enumerate(res["link"], len(res["seg"])):
        for f in (f1, f2):
            c = cen_r.get((f, r))
            if c is not None: rows.append((ev, f, c[0], c[1], kind))
    pd.DataFrame(rows, columns=["ev", "t", "y", "x", "kind"]).to_parquet(a.out)
    print(len(rows), "points ->", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--card", type=Path, required=True); p.add_argument("--tax", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    points(a)
