"""A whole-movie tracking (a published tracker run on the same Cellpose-SAM masks) scored on the paper's repair
cases, with the scorer of the episodes (harness.agentic.score).

The agent edits the tracking under review inside one case's window. A tracker that is run again changes the whole
movie at once, so its one tracking per movie is scored on every case of that movie:
  removed      a target none of whose items is left in the tracking (target_left, as for an episode)
  introduced   error events the tracking has and the tracking under review has not, counted where they lie in the
               case's window (its frames and its crop: a linking error by the place of its reference cell in the
               later frame, a segmentation error by its first frame's place). An episode's count is over the whole
               field: what an edit does to a track can show outside the window (of the error events Agent-DPO's
               episodes introduced on the 647 cases, 249 of 302 lie inside it). The count here leaves those out,
               which is in the tracker's favour.
  clean        every target removed and nothing introduced in the window
There are no edit rejections and no tool calls. Time is per movie, not per case (baseline.json of the tracking).
Besides the cases: the errors of each whole movie by cause, under review and after, which is where a tracker run
again pays for what it changed outside the windows.

  python experiments/agentic/baseline_cases.py --trk 'work/agentic/v6/baselines/kitge/{well}' [--json out.json]

{well} is the case's well (the card's name: 01_A1c, Fluo-N2DL-HeLa02c, bsub_21f, ...). The case sets are the
paper's (experiments/agentic/paper_numbers.py): work/agentic/eval2 (ComplexEye), work/agentic/v6/test without
bTrack, work/agentic/v6/ood_bsub, work/agentic/v6/ood_epicure. Findings of a tracking are cached next to it
(findings.pkl). A movie without a tracking (the tracker stopped on it) is reported; its cases count as left as they
were: the tracking under review stays, no target removed, nothing introduced. The lines marked "tracked movies only"
leave those cases out.
"""
import argparse, json, pickle, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import config as cfg
from harness.agentic import score as S
from harness.eval import taxonomy as T
from harness.parallel import pmap

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--trk", required=True, help="the tracking's folder, with {well}")
ap.add_argument("--json", type=Path)
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()

CACHE = ROOT / "work/agentic/cache"
SETS = [("ce", "work/agentic/eval2"), ("id", "work/agentic/v6/test"), ("ood_bsub", "work/agentic/v6/ood_bsub"),
        ("ood_epicure", "work/agentic/v6/ood_epicure")]
NAME = {"ce": "ComplexEye", "ood_bsub": "B. subtilis", "ood_epicure": "EpiCure", "ctc02": "CTC 02", "deepsea": "DeepSea",
        "dnn": "DNN", "toiam": "TOIAM"}
KINDS = list(T.SEG_KINDS) + list(T.LINK_KINDS)


def collection(c, s):
    return NAME[s] if s != "id" else NAME[c.get("collection") or "ctc02"]


def in_window(ev, case):
    """An error event (kind, first frame, last frame, (x, y)) inside the case's frames and crop."""
    f0, f1 = case["frames"]; y0, x0, y1, x1 = case["crop"]
    return ev[1] <= f1 and ev[2] >= f0 and ev[3] is not None and x0 <= ev[3][0] < x1 and y0 <= ev[3][1] < y1


cases = [(s, c) for s, d in SETS for c in json.load(open(ROOT / d / "cases.json")) if not (s == "id" and c.get("collection") == "btrack")]
wells = {}
for s, c in cases:
    wells.setdefault(c["well"], (s, c))
rows, movies, missing = [], {}, []
for well, (s, c0) in sorted(wells.items()):
    d = ROOT / a.trk.format(well=well)
    card = cfg.Card(cfg.find_card(well))
    base = S.base_findings(card, CACHE, a.workers)
    base_res = S.classify(card, base)
    if not (d / "TRA/man_track.txt").exists():          # no tracking: the tracking under review stays
        missing.append(well)
        ib = S.items(base, base_res)
        for s2, c in cases:
            if c["well"] == well:
                rows.append({"set": s2, "id": c["id"], "well": well, "collection": collection(c, s2), "kinds": [t["kind"] for t in c["targets"]],
                             "targets": [dict(zip(("left", "of"), S.target_left(t, ib, base))) for t in c["targets"]], "introduced": [], "tracked": False})
        continue
    pk = d / "findings.pkl"
    if pk.exists() and pk.stat().st_mtime > (d / "TRA/man_track.txt").stat().st_mtime:
        found = pickle.loads(pk.read_bytes())
    else:
        found = pmap(T._findings_of_files, [(f, str(d / "SEG"), str(card.gt(card.reference) / "SEG")) for f in range(card.n_frames)], a.workers)
        pk.write_bytes(pickle.dumps(found))
    res = S.classify(card, found, T.parents(d / "TRA/man_track.txt"))
    ib, ia = S.items(base, base_res), S.items(found, res)
    intro = S._artifact_events(S.events({k: v for k, v in ia.items() if k not in ib}))
    fixed = S._artifact_events(S.events({k: v for k, v in ib.items() if k not in ia}))
    count = lambda r: {k: sum(1 for e in r["seg"] if e[0] == k) for k in T.SEG_KINDS} | {k: sum(1 for e in r["link"] if e[0] == k) for k in S.link_kinds(card)}
    meta = json.loads((d / "baseline.json").read_text()) if (d / "baseline.json").exists() else {}
    movies[well] = {"collection": collection(c0, s), "set": s, "frames": card.n_frames, "before": count(base_res), "after": count(res),
                    "fixed": len(fixed), "introduced": len(intro), "seconds": meta.get("seconds")}
    for s2, c in cases:
        if c["well"] != well:
            continue
        tg = [dict(zip(("left", "of"), S.target_left(t, ia, base))) for t in c["targets"]]
        rows.append({"set": s2, "id": c["id"], "well": well, "collection": collection(c, s2), "kinds": [t["kind"] for t in c["targets"]],
                     "targets": tg, "introduced": [list(e) for e in intro if in_window(e, c)], "tracked": True})


def line(rr):
    n = len(rr); T_ = sum(len(r["targets"]) for r in rr); rem = sum(1 for r in rr for x in r["targets"] if x["left"] == 0)
    clean = sum(1 for r in rr if all(x["left"] == 0 for x in r["targets"]) and not r["introduced"])
    new = sum(len(r["introduced"]) for r in rr)
    return {"cases": n, "targets": T_, "removed": rem, "clean": clean, "introduced": new}


def show(name, o):
    print(f"  {name:12s} n {o['cases']:3d} removed {o['removed']}/{o['targets']} = {100 * o['removed'] / max(o['targets'], 1):.1f}% "
          f"clean {o['clean']} = {100 * o['clean'] / max(o['cases'], 1):.1f}% new {o['introduced']}")


out = {"tracking": a.trk, "missing": missing, "groups": {}, "kinds": {}, "movies": movies, "cases": rows}
print(f"== {a.trk}" + (f"   no tracking for {len(missing)} movies: {' '.join(missing)}" if missing else ""))
groups = [("id", lambda r: r["set"] in ("ce", "id")), ("ood", lambda r: r["set"].startswith("ood")), ("pooled", lambda r: True)]
groups += [(n, lambda r, n=n: r["collection"] == n) for n in NAME.values()]
for name, sel in groups:
    out["groups"][name] = o = line([r for r in rows if sel(r)])
    show(name, o)
if missing:
    print("  tracked movies only")
    out["tracked_only"] = {}
    for name, sel in groups:
        if any(sel(r) and not r["tracked"] for r in rows):
            out["tracked_only"][name] = o = line([r for r in rows if sel(r) and r["tracked"]])
            show(name, o)
print("  targets removed by kind")
by = defaultdict(lambda: [0, 0])
for r in rows:
    for k, x in zip(r["kinds"], r["targets"]):
        by[k][1] += 1; by[k][0] += x["left"] == 0
for k in KINDS:
    if by[k][1]:
        out["kinds"][k] = by[k]
        print(f"    {k:16s} {by[k][0]}/{by[k][1]} = {100 * by[k][0] / by[k][1]:.1f}%")
print("  whole movies: error events under review -> after (the movies with cases)")
for name in NAME.values():
    mm = [m for m in movies.values() if m["collection"] == name]
    if not mm:
        continue
    b = {k: sum(m["before"].get(k, 0) for m in mm) for k in KINDS}; af = {k: sum(m["after"].get(k, 0) for m in mm) for k in KINDS}
    sec = [m["seconds"] for m in mm if m["seconds"] is not None]
    out["groups"][name] |= {"movies": len(mm), "before": b, "after": af, "seconds_per_movie": sum(sec) / len(sec) if sec else None,
                            "seconds_per_frame": sum(sec) / sum(m["frames"] for m in mm if m["seconds"] is not None) if sec else None}
    print(f"    {name:12s} {len(mm):2d} movies  total {sum(b.values())} -> {sum(af.values())}   " +
          "  ".join(f"{k} {b[k]}->{af[k]}" for k in KINDS if b[k] or af[k]) + (f"   {sum(sec) / len(sec):.0f} s per movie" if sec else ""))
if a.json:
    a.json.write_text(json.dumps(out, indent=1, default=str) + "\n")
