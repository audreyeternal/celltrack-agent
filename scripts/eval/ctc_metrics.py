"""General cell-tracking metrics of a tracking against its reference, with py-ctcmetrics (Kaiser et al., the Cell
Tracking Challenge's measures and the common multi-object-tracking ones; installed in output/envs/ctcmetrics):
  DET, SEG, TRA (normalised AOGM, the challenge's), LNK, OP_CSB, OP_CTB      technical measures of the challenge
  CT, TF, BC(i), CCA, BIO(i), OP_CLB(i)                                      its biological measures (complete tracks,
                                                                              track fractions, branching correctness with a
                                                                              tolerance of i frames, cell-cycle accuracy)
  CHOTA, HOTA, DetA, AssA, MOTA, IDF1, MT/ML                                 higher-order and MOT measures
A tracking is a CTC folder with SEG/man_seg###.tif (the masks) and TRA/man_track.txt; it is linked into the layout the
package reads (mask###.tif, res_track.txt) in a temporary folder; a label absent inside its own span (the harness links
over gaps that way) is split there into parent-linked pieces, the format the challenge (and the package) requires.

  python scripts/eval/ctc_metrics.py <out.tsv> <name>=<dir pattern with {coll} {seq} {trk}> ... --split <tsv> [--role test]
Rows are appended to <out.tsv> (sequence, tracking, metrics); one process per sequence and tracking.
"""
import argparse, csv, json, os, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "output/envs/ctcmetrics"))
KEEP = ["Valid", "DET", "SEG", "TRA", "LNK", "OP_CSB", "OP_CTB", "CT", "TF", "BC(0)", "BC(2)", "CCA", "BIO(0)", "OP_CLB(0)",
        "CHOTA", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "MT", "ML", "AOGM", "gt_divisions", "tp_div(2)", "fp_div(2)", "fn_div(2)"]


def gapless(res, tmp):
    """Write the tracking into tmp in the package's layout, with no label absent inside its own span. The harness's
    composition keeps one label across frames a cell is missing in (a link over a gap); the challenge's format does not
    (py-ctcmetrics then marks the result invalid and scores nothing), and encodes such a link as a new track whose parent
    is the piece before it, as its own references do. So each piece after a gap becomes a new label, parent the previous
    piece, and the children of the label follow its last piece. A tracking without gaps is linked unchanged.
    Returns the number of gaps split."""
    import numpy as np, tifffile
    segs = sorted((res / "SEG").glob("man_seg*.tif"))
    tracks = np.loadtxt(res / "TRA/man_track.txt", dtype=np.int64, ndmin=2)
    imgs, where = {}, {}
    for f in segs:
        x = tifffile.imread(f); t = int(f.stem[7:]); imgs[t] = f
        for l in np.unique(x):
            if l:
                where.setdefault(int(l), []).append(t)
    rows, relabel, last, nxt, gaps = [], {}, {}, int(max(where, default=0)) + 1, 0
    nxt = max(nxt, int(tracks[:, 0].max()) + 1 if len(tracks) else 1)
    for l, b, e, p in tracks.tolist():
        fr = sorted(where.get(l, []))
        pieces = [] if not fr else [[fr[0], fr[0]]]
        for t in fr[1:]:
            if t == pieces[-1][1] + 1:
                pieces[-1][1] = t
            else:
                pieces.append([t, t])
        if len(pieces) <= 1:
            rows.append([l, b, e, p]); last[l] = l; continue
        gaps += len(pieces) - 1
        rows.append([l, pieces[0][0], pieces[0][1], p]); prev = l
        for b2, e2 in pieces[1:]:
            rows.append([nxt, b2, e2, prev])
            for t in range(b2, e2 + 1):
                relabel.setdefault(t, {})[l] = nxt
            prev = nxt; nxt += 1
        last[l] = prev
    if gaps:   # children of a split label hang from its last piece (pieces made here keep their own parents)
        made = {r[0] for r in rows} - set(tracks[:, 0].tolist())
        rows = [[l, b, e, last.get(p, p) if l not in made else p] for l, b, e, p in rows]
    for t, f in imgs.items():
        out = Path(tmp) / f"mask{f.stem[7:]}.tif"
        if t in relabel:
            x = tifffile.imread(f).astype(np.uint32)
            for a, b in relabel[t].items():
                x[x == a] = b
            tifffile.imwrite(out, x.astype(np.uint16) if x.max() < 65536 else x)
        else:
            os.symlink(f.resolve(), out)
    if gaps:
        np.savetxt(Path(tmp) / "res_track.txt", np.array(rows, dtype=np.int64), fmt="%d")
    else:
        os.symlink((res / "TRA/man_track.txt").resolve(), Path(tmp) / "res_track.txt")
    return gaps


def run(job):
    coll, seq, name, res, root, ref = job
    from ctc_metrics.scripts.evaluate import evaluate_sequence
    gt = ROOT / root / f"{ref}_GT"
    with tempfile.TemporaryDirectory() as tmp:
        gaps = gapless(res, tmp)
        if gaps:
            print(f"{seq} {name}: {gaps} gaps inside labels split into parent links", file=sys.stderr)
        sys.stdout = open(os.devnull, "w")
        try:
            r = evaluate_sequence(tmp, str(gt), threads=4)
        finally:
            sys.stdout = sys.__stdout__
    return coll, seq, name, {k: r.get(k) for k in KEEP}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+")
    p.add_argument("--split", type=Path, default=ROOT / "experiments/agentic/collection_config/split.tsv")
    p.add_argument("--role", default="test")
    p.add_argument("--seqs", nargs="*", help="limit to these trackings")
    p.add_argument("--jobs", type=int, default=24)
    a = p.parse_args()
    rows = [r for r in csv.DictReader(open(a.split), delimiter="\t") if r["role"].startswith(a.role)
            and (not a.seqs or r["tracking"] in a.seqs)]
    jobs = []
    for r in rows:
        for spec in a.runs:
            name, pat = spec.split("=", 1)
            res = ROOT / pat.format(coll=r["collection"], seq=r["sequence"], trk=r["tracking"], root=r.get("root", "data/" + r["collection"]))
            if (res / "TRA/man_track.txt").exists():
                jobs.append((r["collection"], r["sequence"], name, res, r.get("root", "data/" + r["collection"]), r.get("reference", r["sequence"])))
            else:
                print(f"{r['tracking']} {name}: no tracking at {res}", file=sys.stderr)
    new = not a.out.exists()
    with open(a.out, "a") as f, ProcessPoolExecutor(a.jobs) as ex:
        if new:
            f.write("collection\tsequence\ttracking\t" + "\t".join(KEEP) + "\n")
        for coll, seq, name, m in ex.map(run, jobs):
            f.write(f"{coll}\t{seq}\t{name}\t" + "\t".join("" if m[k] is None else f"{m[k]:.4f}" if isinstance(m[k], float) else str(m[k]) for k in KEEP) + "\n")
            f.flush()
            print(seq, name, {k: m[k] for k in ("Valid", "TRA", "DET", "LNK", "CHOTA", "HOTA", "IDF1", "BC(2)")}, flush=True)
