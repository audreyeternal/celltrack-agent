"""Errors by cause (harness.eval.taxonomy) and the divisions one by one of trackings of the test sequences of
experiments/agentic/collection_config/split.tsv (new collections), using the module
scripts/ctc/score.py as it is, its data directory pointed at the collection, no field of interest (objects whose
centre is within 10 px of the edge are left out, the taxonomy's default).

  python scripts/eval/collection_score.py <name>=<dir pattern with {coll} {seq} {trk}> ... [--role test] [--jobs 32]
Writes work/allsets_v1/taxonomy/<seq>_<name>.json and work/allsets_v1/scores.tsv (one row per sequence and tracking; rows of earlier
calls are kept), and prints the sums by collection.
"""
import argparse, csv, importlib.util, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/allsets_v1"
SHOW = ["merge", "split", "miss", "artifact", "break", "wrong link", "ref divisions", "div found", "tracker divisions", "false"]


def load():
    spec = importlib.util.spec_from_file_location("ctc_score", ROOT / "scripts/ctc/score.py")
    sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
    sc.FOI = defaultdict(int); sc.OUT = OUT
    return sc


def one(job):
    coll, seq, trk, name, gt = job
    sc = load(); sc.DATA = ROOT / "data" / coll
    row = sc.score(seq, name, gt)
    row["errors"] = sum(row[k] for k in sc.SEG + ["break", "wrong link"])
    return {"collection": coll, "tracking_of": trk, **row}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--split", type=Path, default=ROOT / "experiments/agentic/collection_config/split.tsv")
    p.add_argument("--role", default="test")
    p.add_argument("--jobs", type=int, default=32)
    a = p.parse_args()
    seqs = [r for r in csv.DictReader(open(a.split), delimiter="\t") if r["role"].startswith(a.role) and r["collection"] not in ("complexeye", "ctc")]
    jobs = []
    for r in seqs:
        for spec in a.runs:
            name, pat = spec.split("=", 1)
            gt = ROOT / pat.format(coll=r["collection"], seq=r["sequence"], trk=r["tracking"])
            if (gt / "TRA/man_track.txt").exists():
                jobs.append((r["collection"], r["sequence"], r["tracking"], name, gt))
            else:
                print(f"{r['tracking']} {name}: no tracking at {gt}", file=sys.stderr)
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    if not rows:
        sys.exit("no tracking to score")
    tsv = OUT / "scores.tsv"
    keys = list(rows[0])
    old = {}
    if tsv.exists():
        head, *lines = tsv.read_text().strip().split("\n")
        if head.split("\t") == keys:
            old = {tuple(l.split("\t")[1:4:2]): l for l in lines}
    for r in rows:
        old[(r["tracking_of"], r["tracking"])] = "\t".join(str(r[k]) for k in keys)
    tsv.write_text("\t".join(keys) + "\n" + "\n".join(old[k] for k in sorted(old)) + "\n")
    tot = defaultdict(lambda: defaultdict(int))
    role = {r["tracking"]: ("unseen" if r["role"] == "test-unseen" else r["collection"]) for r in seqs}
    for r in rows:
        for k in ["errors"] + SHOW:
            tot[(role[r["tracking_of"]], r["tracking"])][k] += int(r[k] or 0)
    print(f"{'collection':10s} {'tracking':22s} {'errors':>7s} " + " ".join(f"{k[:9]:>9s}" for k in SHOW))
    for (c, n), v in sorted(tot.items()):
        print(f"{c:10s} {n:22s} {v['errors']:7d} " + " ".join(f"{v[k]:9d}" for k in SHOW))
