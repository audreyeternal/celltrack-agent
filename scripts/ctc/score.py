"""A tracking of the CTC sequences against the reference (data/ctc/<seq>_GT): errors by cause (harness.eval.taxonomy)
and the divisions one by one.

  python scripts/ctc/score.py <name>=<dir pattern> ... [--only <seq> ...]
  e.g.  greedy='data/ctc/{seq}c_GT'  nodiv='work/ctc/greedy_nodiv/{seq}c_GT'

A reference division is a parent with two or more daughters in man_track.txt (a parent with one child is a track that
skipped frames, counted apart as a gap link). With the taxonomy's clean matches (a tracker mask and a reference cell
that are each other's only partner), a daughter is linked right when the tracker id on her first clean frame is the id
on the mother's last clean frame before it, or a tracker daughter of that id. A division is
  found      every daughter is linked right and the tracker has a division there (a parent link);
  partial    some daughter is linked right (usually the mother's track runs on into one daughter, the other starts new);
  missed     no daughter is linked right;
  not clean  the mother has no clean match before the division or a daughter has none: segmentation, not linking.
Why a division was not found, by what the segmentation gave the linker around it (b: first frame of the daughters):
  mother gap    the mother has no clean match at b-1 (not drawn, merged or split in her last frames);
  daughter gap  the mother is clean at b-1, a daughter has no clean match in her first frame;
  linking       mother and daughters are clean at b-1 and b, and the link is still wrong.
A tracker division (a tracker parent with two or more daughters) is right when it is the one that found a reference
division, otherwise false. What a false one is, from the reference under its daughters' masks in their first frame
(a mask lies on the reference cell that holds more than half of it, on none when no cell does):
  one cell     both daughters lie on one reference cell (one cell drawn as two masks);
  no cell      a daughter lies on no reference cell (debris, a fragment of a dying cell, a cell the reference left out);
  sisters      the daughters lie on reference sisters: a real division the count above could not credit (the mother or
               a daughter without a clean match, or the reference daughters without a parent);
  neighbour    the daughters lie on two unrelated reference cells (a neighbour taken for a daughter).
Timing: first frame of the tracker's daughters minus first frame of the reference's.
Field of interest: the challenge's annotators marked only cells that reach into the frame eroded by E pixels (25 or 50,
by dataset; Annotation procedure.pdf of the challenge), so a cell that lies wholly in the border band has no reference.
Objects whose centre is within E px of the image edge are therefore not counted (harness.eval.taxonomy's EDGE_PX, 10 px
elsewhere), and a tracker division whose daughters all start there is no tracker division here.
Writes work/ctc/taxonomy/<seq>_<name>.json (every event) and work/ctc/baseline.tsv (one row per sequence and tracking).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.eval import taxonomy

DATA, OUT = ROOT / "data/ctc", ROOT / "work/ctc"
FOI = {"DIC-C2DH-HeLa": 50, "Fluo-C2DL-Huh7": 50, "Fluo-C2DL-MSC": 50, "Fluo-N2DH-GOWT1": 50, "PhC-C2DH-U373": 50,
       "BF-C2DL-HSC": 25, "BF-C2DL-MuSC": 25, "Fluo-N2DL-HeLa": 25, "PhC-C2DL-PSC": 25, "Fluo-N2DH-SIM+": 0}


def border(seq):
    """Pixels from the image edge within which an object's centre is not counted in this sequence."""
    return max(10, FOI[seq[:-2]])


def outside(seq, parents, tkids, trk, gt):
    """The tracker divisions (parent ids) whose daughters all start with their centre in the border band."""
    import tifffile
    e, out = border(seq), set()
    for p in parents:
        b = min(trk[d][0] for d in tkids[p])
        tl = tifffile.imread(gt / "SEG" / f"man_seg{b:03d}.tif")
        h, w = tl.shape
        inside = False
        for d in tkids[p]:
            ys, xs = np.nonzero(tl == d)
            if len(ys) and e <= ys.mean() <= h - e and e <= xs.mean() <= w - e:
                inside = True
        if not inside:
            out.add(p)
    return out
SEG, LINK = ["merge", "split", "miss", "artifact"], ["break", "wrong link", "false division"]


def man_track(path):
    return {i: (b, e, p) for i, b, e, p in (map(int, l.split()) for l in Path(path).read_text().split("\n") if l.strip())}


def divisions(ref, trk, clean):
    """-> (counts of found / partial / missed / not clean, causes of the not found, tracker divisions, false ones,
    the tracker's daughters per parent, timing offsets of the found, {reference mother: found / partial / ...})."""
    kids, tkids = defaultdict(list), defaultdict(list)
    for i, (b, e, p) in ref.items():
        if p:
            kids[p].append(i)
    for i, (b, e, p) in trk.items():
        if p:
            tkids[p].append(i)
    n, right, dt, status = dict.fromkeys(("found", "partial", "missed", "not clean"), 0), set(), [], {}
    why = dict.fromkeys(("mother gap", "daughter gap", "linking"), 0)
    for p, ds in kids.items():
        if len(ds) < 2:
            continue
        ok, via, off, bad = 0, set(), [], False
        for d in ds:
            obs = clean.get(d)
            before = [o for o in clean.get(p, []) if obs and o[0] < obs[0][0]]
            if not before:
                bad = True
                continue
            t1, t2 = before[-1][1], obs[0][1]
            ok += t2 == t1 or trk[t2][2] == t1
            if trk[t2][2] == t1:
                via.add(t1); off.append(trk[t2][0] - ref[d][0])
        if ok == len(ds) and via and len(tkids[next(iter(via))]) >= 2:
            n["found"] += 1; right |= via; dt += off; status[p] = "found"
        else:
            status[p] = "not clean" if bad else "partial" if ok else "missed"
            n[status[p]] += 1
            b = min(ref[d][0] for d in ds)
            if not any(f == b - 1 for f, _ in clean.get(p, [])):
                why["mother gap"] += 1
            elif any(not clean.get(d) or clean[d][0][0] != ref[d][0] for d in ds):
                why["daughter gap"] += 1
            else:
                why["linking"] += 1
    tdiv = [p for p, ds in tkids.items() if len(ds) >= 2]
    return n, why, len(tdiv), [p for p in tdiv if p not in right], tkids, dt, status


def false_kinds(false, tkids, ref, trk, gt, ref_dir):
    import tifffile
    n = dict.fromkeys(("one cell", "no cell", "sisters", "neighbour"), 0)
    for p in false:
        b = min(trk[d][0] for d in tkids[p])
        tl, rl = tifffile.imread(gt / "SEG" / f"man_seg{b:03d}.tif"), tifffile.imread(ref_dir / "SEG" / f"man_seg{b:03d}.tif")
        on = []
        for d in tkids[p]:
            if trk[d][0] != b:
                continue
            ids, k = np.unique(rl[tl == d], return_counts=True)
            on.append(int(ids[k.argmax()]) if len(ids) and 2 * k.max() > k.sum() else 0)
        if 0 in on or len(on) < 2:
            n["no cell"] += 1
        elif len(set(on)) == 1:
            n["one cell"] += 1
        elif len({ref[r][2] for r in on}) == 1 and ref[on[0]][2]:
            n["sisters"] += 1
        else:
            n["neighbour"] += 1
    return n


def score(seq, name, gt):
    ref_dir = DATA / f"{seq}_GT"
    n = len(list((ref_dir / "SEG").glob("man_seg*.tif")))
    ref, trk = man_track(ref_dir / "TRA/man_track.txt"), man_track(gt / "TRA/man_track.txt")
    taxonomy.EDGE_PX = border(seq)
    res = taxonomy.classify_dirs(gt / "SEG", ref_dir / "SEG", n, {i: v[2] for i, v in ref.items() if v[2]},
                                 {i: v[2] for i, v in trk.items() if v[2]})
    (OUT / "taxonomy").mkdir(parents=True, exist_ok=True)
    (OUT / "taxonomy" / f"{seq}_{name}.json").write_text(json.dumps({"summary": taxonomy.summary(res), **res}, default=list))
    ev = lambda k: sum(1 for e in res["seg"] + res["link"] if e[0] == k)
    n_kids = defaultdict(int)
    for b, e, p in ref.values():
        n_kids[p] += 1
    md = [e for e in res["link"] if e[0] == "missed division"]
    div_links = sum(1 for e in md if n_kids[ref[e[1]][2]] >= 2)
    d, why, tdiv, false, tkids, dt, _ = divisions(ref, trk, res["clean"])
    out = outside(seq, false, tkids, trk, gt)
    false, tdiv = [p for p in false if p not in out], tdiv - len(out)
    fk = false_kinds(false, tkids, ref, trk, gt, ref_dir)
    row = {"sequence": seq, "tracking": name, "ref cells x frames": sum(e - b + 1 for b, e, _ in ref.values()),
           "ref divisions": sum(d.values()), **{k: ev(k) for k in SEG + LINK}, "missed daughter link": div_links,
           "missed gap link": len(md) - div_links, **{f"div {k}": v for k, v in d.items()}, **{f"why {k}": v for k, v in why.items()},
           "tracker divisions": tdiv, "false": len(false), **{f"false {k}": v for k, v in fk.items()},
           "timing median": float(np.median(dt)) if dt else "", "within 1 frame": round(float(np.mean(np.abs(dt) <= 1)), 2) if dt else ""}
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="<name>=<dir pattern with {seq}>")
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    seqs = [l.split("\t")[0] for l in (DATA / "manifest.tsv").read_text().strip().split("\n")[1:]]
    rows = []
    for seq in seqs:
        if a.only and seq not in a.only:
            continue
        for r in a.runs:
            name, pat = r.split("=", 1)
            gt = ROOT / pat.format(seq=seq)
            if not (gt / "TRA/man_track.txt").exists():
                print(f"{seq} {name}: no tracking at {gt}", file=sys.stderr)
                continue
            rows.append(score(seq, name, gt))
            print("  ".join(f"{k}={v}" for k, v in rows[-1].items()), flush=True)
    if not rows:
        sys.exit("no tracking to score")
    tsv = OUT / "baseline.tsv"
    old = {}
    if tsv.exists():
        head, *lines = tsv.read_text().strip().split("\n")
        if head.split("\t") == list(rows[0]):
            old = {tuple(l.split("\t")[:2]): l for l in lines}
    for r in rows:
        old[(r["sequence"], r["tracking"])] = "\t".join(str(v) for v in r.values())
    tsv.write_text("\t".join(rows[0]) + "\n" + "\n".join(old[k] for k in sorted(old)) + "\n")
