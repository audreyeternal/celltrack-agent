"""Segmentation of data/bsub against its reference, per frame, by the scorer's own rule (harness/eval/taxonomy.py: a mask and
a reference cell are partners when one covers more than half of the other; objects whose centroid is within 10 px of
the image edge are not counted): miss, artifact, merge, split per reference cell-frame, plus F1 at IoU 0.5.

  python experiments/agentic/bsub_seg_eval.py f b v OP        # suffixes: data/bsub/<seq><suf>_cpsam/m###.tif;
                                                               # OP = the source's Omnipose (trained on this data)
Prints one table per condition (low / high nutrient) and all, and writes work/ood_bsub/seg_eval.tsv (per sequence).
"""
import csv, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, tifffile

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/bsub"
SRC = D / "source/dataset/dataset_b_subtilis"
COVER, EDGE = 0.5, 10


def pred_path(seq, suf, t):
    if suf == "OP":
        return SRC / f"{seq}_OP" / f"res_seg{t:03d}.tif"
    d = D / f"{seq}{suf}_cpsam"
    p = d / f"m{t:03d}.tif"
    return p if p.exists() else sorted(d.glob(f"*{t:03d}.tif"))[0]


def inner_ids(m):
    h, w = m.shape
    ids = np.unique(m[m > 0])
    keep = set()
    for i in ids:
        ys, xs = np.nonzero(m == i)
        y, x = ys.mean(), xs.mean()
        if min(y, x, h - 1 - y, w - 1 - x) > EDGE:
            keep.add(int(i))
    return keep


def one(job):
    seq, suf = job
    T = len(list((D / seq).glob("t*.tif")))
    c = defaultdict(int)
    for t in range(T):
        r = tifffile.imread(D / f"{seq}_GT/SEG/man_seg{t:03d}.tif").astype(np.int64)
        p = tifffile.imread(pred_path(seq, suf, t)).astype(np.int64)
        ri, pi = inner_ids(r), inner_ids(p)
        ar = dict(zip(*np.unique(r[r > 0], return_counts=True)))
        ap = dict(zip(*np.unique(p[p > 0], return_counts=True)))
        both = (r > 0) & (p > 0)
        pairs = defaultdict(int)
        for a, b in zip(r[both], p[both]):
            pairs[(a, b)] += 1
        rp, pr = defaultdict(set), defaultdict(set)
        tp = 0
        for (a, b), n in pairs.items():
            if n > COVER * ar[a] or n > COVER * ap[b]:
                rp[a].add(b); pr[b].add(a)
            if n / (ar[a] + ap[b] - n) > 0.5 and a in ri:
                tp += 1
        c["ref"] += len(ri); c["pred"] += len(pi); c["tp"] += tp
        c["miss"] += sum(1 for a in ri if not rp[a])
        c["split"] += sum(1 for a in ri if len(rp[a]) > 1)
        c["merge"] += sum(1 for b in pi if len(pr[b]) > 1)
        c["artifact"] += sum(1 for b in pi if not pr[b])
    return seq, suf, dict(c)


if __name__ == "__main__":
    sufs = sys.argv[1:] or ["f"]
    seqs = sorted(d.name for d in D.iterdir() if d.is_dir() and d.name.isdigit())
    with ProcessPoolExecutor(32) as ex:
        res = list(ex.map(one, [(s, f) for f in sufs for s in seqs]))
    out = ROOT / "work/ood_bsub/seg_eval.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["ref", "pred", "tp", "miss", "artifact", "merge", "split"]
    with open(out, "w") as f:
        f.write("sequence\tsegmenter\t" + "\t".join(keys) + "\n")
        for s, suf, c in res:
            f.write(f"{s}\t{suf}\t" + "\t".join(str(c.get(k, 0)) for k in keys) + "\n")
    cond = lambda s: "high" if 13 <= int(s) <= 26 else "low"
    print("| condition | segmenter | ref cell-frames | miss % | artifact / 100 ref | merge / 100 | split / 100 | F1@0.5 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for g in ("low", "high", "all"):
        for suf in sufs:
            c = defaultdict(int)
            for s, f2, cc in res:
                if f2 == suf and (g == "all" or cond(s) == g):
                    for k, v in cc.items():
                        c[k] += v
            f1 = 2 * c["tp"] / (c["ref"] + c["pred"]) if c["ref"] + c["pred"] else 0
            r = c["ref"] or 1
            print(f"| {g} | {suf} | {c['ref']} | {100 * c['miss'] / r:.1f} | {100 * c['artifact'] / r:.1f} | "
                  f"{100 * c['merge'] / r:.1f} | {100 * c['split'] / r:.1f} | {f1:.3f} |")
