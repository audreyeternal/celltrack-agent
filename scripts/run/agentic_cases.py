"""Case sets for the agentic harness beyond probe 1 (2026-11-25):

  test    the test wells (01_A1c, 01_A2c, 01_A3c): probe 1's 28 cases plus more of each true error kind, pure as in
          probe 1 (the flagged tracks have errors of one kind only), and controls; for evaluation only
  train   the 10 training wells: events of every kind (mixed allowed), stratified, plus controls; for trajectories

  python scripts/run/agentic_cases.py test --out work/agentic/eval2 --per-kind 30 --controls 20
  python scripts/run/agentic_cases.py train --out work/agentic/train1 --n 1600
  relabel a copy of a case set with merges also owned by the swallowed cells' tracks (2026-11-27):
  python scripts/run/agentic_cases.py relabel --cases work/agentic/train1/cases.json \
      --out work/agentic/train1/cases_merge_owners.json --runs work/agentic/train1/*/

  ctc     cells that divide (2026-11-26): every event of the 20 CTC sequences (cards/ctc/<seq>c.yaml, the endpoint
          queue's events work/runs/<seq>c_events_endpoints) with its targets and with what its divisions are
          (ctc_divisions), as a pool to draw case sets from, and a table of how many there are. The 01 sequences are
          for training, the 02 sequences for testing (the segmentation model of these trackings was fine-tuned on 01).
  python scripts/run/agentic_cases.py ctc --out work/agentic/ctc1
"""
import argparse, json, random, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run.agentic_probe import KINDS, errors_of, card_of, base_of

TEST = ["01_A1c", "01_A2c", "01_A3c"]
TRAIN = ["02_F2z", "04_G8z", "08_C4z", "08_D7c", "17_C8c", "03_F2c", "08_A7c", "08_H4c", "09_A1c", "02_F8c"]


def merge_swallowed(well):
    """{(merge key, first frame): tracker ids of the swallowed cells}: for each reference cell of a merge, the track of
    its clean match just before the merge and just after it, less the tracks that hold the merged mask. The screen's
    alarm sits on these tracks (they end before the merge and start after it), while errors_of files the merge under
    the mask's track only (2026-11-27)."""
    found, res = base_of(well)
    by_f = {x[0]: x for x in found}
    out = {}
    for kind, key, s, e in res["seg"]:
        if kind != "merge":
            continue
        holders = set()
        for f in range(s, e + 1):
            holders |= {t for t, rs in by_f[f][4].items() if len(rs) >= 2 and set(key) <= set(rs)}
        sw = set()
        for r in key:
            obs = res["clean"].get(r, [])
            sw |= set([t for f, t in obs if f < s][-1:]) | set([t for f, t in obs if f > e][:1])
        out[(tuple(key), s)] = sorted(int(t) for t in sw - holders)
    return out


def events_with_targets(well, events_name, merge_owners=False):
    """merge_owners: a merge is also a target of the events whose focus is a swallowed cell's track (merge_swallowed);
    every merge target then carries "swallowed" (those tracks) and "role": "mask" when the focus holds the merged
    mask, "swallowed" when the focus is a swallowed cell, "both"."""
    card = card_of(well)
    errs = errors_of(well)
    if merge_owners:
        sw = merge_swallowed(well)
        errs = [dict(e, swallowed=sw[(tuple(e["key"]), e["first"])]) if e["kind"] == "merge" else e for e in errs]
    owners = lambda e: set(e["ids"]) | set(e.get("swallowed", []))
    ed = ROOT / "work" / "runs" / f"{well}_events_{events_name}"
    if not ed.exists():                # another collection (2026-11-26): events_name is the run directory itself, and
        ed = ROOT / events_name        # the alarms are every interior track end and start (scripts/ctc/endpoints.py)
    events = json.loads((ed / "events.json").read_text())
    ap = card.workspace / "anchors_endpoint10.json"
    anchors = json.loads((ap if ap.exists() else card.workspace / "anchors_endpoints.json").read_text())
    out = []
    for ev in events:
        y0, x0, y1, x1 = ev["crop"]
        f0, f1 = ev["frames"]
        foc = set(ev["focus"])
        inside = [e for e in errs if e["first"] <= f1 and e["last"] >= f0 and x0 <= e["x"] <= x1 and y0 <= e["y"] <= y1]
        own = [e for e in inside if owners(e) & foc]
        near = any(owners(e) & foc and e["first"] <= f1 + 3 and e["last"] >= f0 - 3 for e in errs)
        if merge_owners:
            own = [dict(e, role=("both" if set(e["ids"]) & foc and set(e["swallowed"]) & foc else
                                 "mask" if set(e["ids"]) & foc else "swallowed")) if e["kind"] == "merge" else e
                   for e in own]
        kinds = Counter(e["kind"] for e in own)
        out.append({"id": f"{well}_{ev['id']}", "well": well, "t": ev["t"], "focus": ev["focus"], "frames": ev["frames"],
                    "crop": ev["crop"], "screen_kinds": ev.get("reasons"), "n_other": len(inside) - len(own),
                    "alarms": [al for al in anchors if al["id"] in ev["focus"] and f0 - 1 <= al["t"] <= f1 + 1],
                    "kind": ("control" if not own and not near else "near_only" if not own else
                             kinds.most_common(1)[0][0] if len(kinds) == 1 else "mixed"),
                    "pure": len(kinds) == 1 and len(own) <= 2, "targets": own})
    return out


def test(a):
    rng = random.Random(a.seed)
    probe = json.loads((ROOT / "work/agentic/probe1/cases.json").read_text())
    have = {c["id"] for c in probe}
    pool = [c for w in TEST for c in events_with_targets(w, "alarm10w25")]
    cases = list(probe)
    for kind in KINDS + ["control"]:
        cand = [c for c in pool if c["kind"] == kind and (c["pure"] or kind == "control") and c["id"] not in have]
        rng.shuffle(cand)
        n_have = sum(1 for c in cases if c["kind"] == kind)
        want = (a.controls if kind == "control" else a.per_kind) - n_have
        cases += cand[:max(0, want)]
        print(f"{kind}: {len(cand) + n_have} available, {sum(1 for c in cases if c['kind'] == kind)} in the set")
    for c in cases:
        c.pop("pure", None)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} cases ({Counter(c['well'] for c in cases)}) -> {a.out / 'cases.json'}")


def train(a):
    rng = random.Random(a.seed)
    pool = [c for w in TRAIN for c in events_with_targets(w, "alarm10")]
    print("training events by kind:", dict(Counter(c["kind"] for c in pool)))
    print("by well:", dict(Counter(c["well"] for c in pool)))
    # stratified: each kind up to its share, the rare kinds whole; within a kind at most a quarter from one well
    quota = {"break": 0.22, "wrong link": 0.10, "miss": 0.10, "artifact": 0.13, "merge": 0.08, "split": 0.17, "mixed": 0.10,
             "control": 0.06, "near_only": 0.04}
    cases = []
    for kind, q in quota.items():
        cand = [c for c in pool if c["kind"] == kind]
        rng.shuffle(cand)
        n = int(q * a.n)
        cap = max(n // 4, 10)
        per, pick = Counter(), []
        for c in cand:
            if len(pick) >= n:
                break
            if per[c["well"]] < cap:
                pick.append(c); per[c["well"]] += 1
        for c in cand:        # fill up past the cap when a kind is rare in most wells
            if len(pick) >= n:
                break
            if c not in pick:
                pick.append(c)
        cases += pick
        print(f"{kind}: {len(cand)} available, picked {len(pick)}")
    rng.shuffle(cases)
    for c in cases:
        c.pop("pure", None)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} cases -> {a.out / 'cases.json'}")


def _merge_gone(target, fixed, by_f):
    """Whether an episode's fixed events (its score's "fixed": [kind, first, last, (x, y) of the merge key's first
    reference cell in the first frame]) cover every frame of a merge target."""
    k0, need, got = target["key"][0], set(range(target["first"], target["last"] + 1)), set()
    for kind, fs, fe, where in fixed:
        if kind != "merge" or not where or fs > target["last"] or fe < target["first"]:
            continue
        o = by_f[fs][3].get(k0)
        if o is not None and abs(o[1] - where[0]) < 1e-6 and abs(o[0] - where[1]) < 1e-6:
            got |= set(range(fs, fe + 1))
    return need <= got


def relabel(a):
    """A copy of a case set with merges also owned by the swallowed cells' tracks (events_with_targets
    merge_owners=True); the input file is not touched. Prints the kinds that change and, with --runs, how many of the
    changed cases have a clean episode (finished, every target gone, no new error, no disk) under the old and the new
    targets."""
    from harness.agentic.tools import draws_disk
    cases = json.loads(a.cases.read_text())
    wells = sorted({c["well"] for c in cases})
    old_pool, new_pool = {}, {}
    for w in wells:
        name = a.events or ("alarm10" if w in TRAIN else "alarm10w25")
        old_pool.update({c["id"]: c for c in events_with_targets(w, name)})
        new_pool.update({c["id"]: c for c in events_with_targets(w, name, merge_owners=True)})
    pool_moves = Counter((old_pool[i]["kind"], new_pool[i]["kind"]) for i in old_pool if old_pool[i]["kind"] != new_pool[i]["kind"])
    out, moves, changed, missing, stale = [], Counter(), set(), 0, 0
    for c in cases:
        n = new_pool.get(c["id"])
        if n is None:
            missing += 1
            out.append(c)
            continue
        stale += old_pool[c["id"]]["kind"] != c["kind"]
        new = dict(c, kind=n["kind"], targets=n["targets"], n_other=n["n_other"], kind_before_merge_owners=c["kind"])
        if [t.get("key", t.get("ref")) for t in new["targets"]] != [t.get("key", t.get("ref")) for t in c["targets"]]:
            changed.add(c["id"])
        if new["kind"] != c["kind"]:
            moves[(c["kind"], new["kind"])] += 1
        out.append(new)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"{len(cases)} cases of {wells}; {missing} not among the events, {stale} whose stored kind differs from a recount")
    print(f"all events of these wells, kinds that change: {dict(pool_moves.most_common())}")
    print(f"cases whose targets change: {len(changed)}; kinds that change: {dict(moves.most_common())}")
    print(f"-> {a.out}")
    if not a.runs:
        return
    by_case = {c["id"]: c for c in out}
    found = {w: {x[0]: x for x in base_of(w)[0]} for w in wells}
    clean_old, clean_new, eps = set(), set(), Counter()
    for run in a.runs:
        for p in run.glob("*/trajectory.json"):
            cid = p.parent.name
            if cid not in changed:
                continue
            t = json.loads(p.read_text())
            sc = t.get("score") or {}
            if t["status"] != "finished" or not sc or sc["introduced"] or draws_disk(t["turns"]):
                continue
            eps[cid] += 1
            old_left = {json.dumps(tg.get("key", tg.get("ref"))) + str(tg["first"]): x["left"]
                        for tg, x in zip(t["case"]["targets"], sc["targets"])}
            if all(v == 0 for v in old_left.values()):
                clean_old.add(cid)
            c = by_case[cid]
            ok = True
            for tg in c["targets"]:
                k = json.dumps(tg.get("key", tg.get("ref"))) + str(tg["first"])
                if k in old_left:
                    ok &= old_left[k] == 0
                elif tg["kind"] == "merge":
                    ok &= _merge_gone(tg, sc["fixed"], found[c["well"]])
                else:
                    ok = False      # a new target of another kind: cannot be told from the score
            if ok:
                clean_new.add(cid)
    print(f"changed cases with a clean episode under the old targets: {len(clean_old)}, under the new: {len(clean_new)} "
          f"(lost {len(clean_old - clean_new)}, kept {len(clean_old & clean_new)}); without any finished disk-free "
          f"episode without new errors: {len(changed - set(eps))}")
    by_kind = Counter(by_case[i]["kind"] for i in clean_new)
    print(f"clean under the new targets, by new kind: {dict(by_kind)}; of the changed cases by new kind: "
          f"{dict(Counter(by_case[i]['kind'] for i in changed))}")


FORMS = ("runs on", "one linked", "both loose")


def ctc_divisions(well):
    """The divisions of a CTC sequence as its tracker and its reference have them (scripts/ctc/score.py's
    reading of found / partial / missed, with harness.agentic.score's rule that the frame of a division counts to
    within one frame).
    -> {"tracker": {mother: {"daughters", "frame", "status", "tag"}}, "reference": {mother: {"daughters", "frame",
        "status", "form", "by"}}, "places": [...], "doubtful": {tracker tracks}}
    tracker status   right (the division that found a reference division), outside (its daughters all start in the
                     border band, where the reference has no cells), unrecorded-looking (false by the reference, but
                     the reference's own masks or tracks speak for a division there: scripts/ctc/divisions.py,
                     work/ctc/unrecorded.json, which holds the tag of every false one), false
    reference status found, partial, missed, not clean; and for a division not found the form the tracker left it in:
                     runs on     the mother's number goes on into one daughter, the other is not her daughter
                     one linked  one daughter is the mother's daughter in the tracking, the other is not
                     both loose  neither daughter is linked to the mother
                     not clean   the mother or a daughter has no clean match: segmentation, not linking
    places           where the reference's masks show a division its man_track.txt does not record (reference ids)
    doubtful         tracker tracks without a reference cell that may well be cells (divisions.doubtful_spurious)"""
    from scripts.ctc import score as CS, divisions as CD
    card = card_of(well)
    seq = card.reference
    _, res = base_of(well)
    ref, trk = CS.man_track(card.gt(seq) / "TRA/man_track.txt"), CS.man_track(card.gt() / "TRA/man_track.txt")
    kids, tkids = {}, {}
    for i, (b, e, par) in ref.items():
        if par:
            kids.setdefault(par, []).append(i)
    for i, (b, e, par) in trk.items():
        if par:
            tkids.setdefault(par, []).append(i)

    def link(m, d):
        """A daughter's link to her mother as the taxonomy reads it under the one-frame rule (right when it is right
        with the division's own frames or without them) -> (same | daughter | loose | None, tracker's mother)."""
        got = []
        for cl in (res["clean"], res["clean_judged"]):
            obs = cl.get(d)
            before = [o for o in cl.get(m, []) if obs and o[0] < obs[0][0]]
            if before:
                t1, t2 = before[-1][1], obs[0][1]
                got.append(("same" if t2 == t1 else "daughter" if trk[t2][2] == t1 else "loose", t1))
        return next((g for g in got if g[0] == "daughter"), next((g for g in got if g[0] == "same"), got[0] if got else (None, None)))
    reference, right = {}, set()
    for m, ds in kids.items():
        if len(ds) < 2:                  # one child: a track that skipped frames
            continue
        links = [link(m, d) for d in ds]
        how = [l[0] for l in links]
        via = {l[1] for l in links if l[0] == "daughter"}
        found = None not in how and "loose" not in how and bool(via) and len(tkids.get(next(iter(via)), [])) >= 2
        if found:
            right |= via
        st = "found" if found else "not clean" if None in how else "partial" if {"same", "daughter"} & set(how) else "missed"
        form = ("found" if found else "not clean" if None in how else "runs on" if "same" in how else
                "one linked" if "daughter" in how else "both loose")
        reference[m] = {"daughters": sorted(ds), "frame": min(ref[d][0] for d in ds), "status": st, "form": form,
                        "by": sorted(int(t) for t in via)}
    false = [m for m, ds in tkids.items() if len(ds) >= 2 and m not in right]
    ctc = card.dataset == "CTC"
    if ctc:
        out = CS.outside(seq, false, tkids, trk, card.gt())
        unrec = json.loads((ROOT / "work/ctc/unrecorded.json").read_text())
        tags = {x["parent"]: x["tag"] for x in unrec["false"] if x["seq"] == seq}
    else:                  # another collection (2026-11-27): the card's border band; no list of unrecorded divisions
        out, tags = _outside_band(card, false, tkids, trk), {}
    tracker = {}
    for m, ds in tkids.items():
        if len(ds) < 2:
            continue
        tag = tags.get(m, "")
        st = ("right" if m in right else "outside" if m in out else
              "unrecorded-looking" if tag.startswith("unrecorded") else "false")
        tracker[m] = {"daughters": sorted(ds), "frame": min(trk[d][0] for d in ds), "status": st, "tag": tag if st != "right" else ""}
    if not ctc:
        return {"tracker": tracker, "reference": reference, "places": [], "doubtful": set()}
    return {"tracker": tracker, "reference": reference, "places": [x for x in unrec["places"] if x["seq"] == seq],
            "doubtful": {t for q, t in CD.doubtful_spurious() if q == seq}}


def _outside_band(card, parents, tkids, trk):
    """The tracker divisions whose daughters all start with their centre within the card's border band."""
    import numpy as np, tifffile
    from harness.agentic.score import edge_px
    e, out = edge_px(card), set()
    for p in parents:
        b = min(trk[d][0] for d in tkids[p])
        tl = tifffile.imread(card.gt() / "SEG" / f"man_seg{b:03d}.tif")
        h, w = tl.shape
        inside = False
        for d in tkids[p]:
            ys, xs = np.nonzero(tl == d)
            if len(ys) and e <= ys.mean() <= h - e and e <= xs.mean() <= w - e:
                inside = True
        if not inside:
            out.add(p)
    return out


def ctc_events(well, events_name="endpoints"):
    """events_with_targets of a CTC sequence, each with "div": the tracker's divisions among its flagged tracks that
    happen in the event's frames, the reference's divisions they or its targets belong to, "label" (what the event is about, as far as divisions go:
    missed <form> / false division / false division, not counted / right division / none) and "doubt": why its right
    answer is not known from the reference (such an event is not for training or testing)."""
    card = card_of(well)
    found, res = base_of(well)
    by_f = {x[0]: x for x in found}
    D = ctc_divisions(well)
    ref_parent = {d: m for m, v in D["reference"].items() for d in v["daughters"]}
    found_by = {t: m for m, v in D["reference"].items() if v["status"] == "found" for t in v["by"]}
    mother_of = {d: m for m, v in D["tracker"].items() for d in v["daughters"]}
    out = []
    for ev in events_with_targets(well, events_name, merge_owners=True):
        foc = set(ev["focus"])
        f0, f1 = ev["frames"]
        y0, x0, y1, x1 = ev["crop"]
        # the tracker's divisions of the flagged tracks that happen in this event (a flagged track born of a division
        # long before the window brings none)
        here = lambda m: f0 - 1 <= D["tracker"][m]["frame"] <= f1 + 1
        tdiv = sorted(m for m in {m for m in D["tracker"] if m in foc} | {mother_of[t] for t in foc if t in mother_of} if here(m))
        counted = {t["t1"] for t in ev["targets"] if t["kind"] == "false division"}
        rdiv = {ref_parent[t["ref"]] for t in ev["targets"] if t["kind"] == "missed division" and t["ref"] in ref_parent}
        rdiv |= {found_by[m] for m in tdiv if m in found_by}
        doubt = []
        if any(D["tracker"][m]["status"] == "unrecorded-looking" for m in tdiv):
            doubt.append("a division of the tracker that the reference does not record but its masks or tracks speak for")
        for pl in D["places"]:
            if not f0 - 3 <= pl["frame"] <= f1 + 3:
                continue
            pos = [by_f[f][3][r] for r in [pl["mother"]] + pl["daughters"] for f in (pl["frame"] - 1, pl["frame"])
                   if 0 <= f < card.n_frames and r in by_f[f][3]]
            if any(y0 <= o[0] <= y1 and x0 <= o[1] <= x1 for o in pos):
                doubt.append(f"the reference's masks show a division at frame {pl['frame']} that its lineage does not record")
                break
        if any(t["kind"] == "artifact" and t["key"] in D["doubtful"] for t in ev["targets"]):
            doubt.append("a target mask on no reference cell that may well be a cell (border band, or a cell the reference left out)")
        forms = sorted({D["reference"][m]["form"] for m in rdiv} & set(FORMS), key=FORMS.index)
        st = {D["tracker"][m]["status"] for m in tdiv}
        label = ("missed, " + forms[0] if forms else
                 "missed, not clean" if any(D["reference"][m]["form"] == "not clean" for m in rdiv) else
                 "false division" if counted else
                 "false division, not counted" if "false" in st else
                 "right division" if "right" in st else
                 "division outside" if st else "none")
        out.append(dict(ev, div={"tracker": {str(m): D["tracker"][m] for m in tdiv}, "reference": {str(m): D["reference"][m] for m in sorted(rdiv)},
                                 "label": label, "doubt": doubt}))
    return out, D


def ctc(a):
    wells = sorted(p.stem for p in (ROOT / "cards" / "ctc").glob("*c.yaml"))
    if a.only:
        wells = [w for w in wells if any(x in w for x in a.only)]
    a.out.mkdir(parents=True, exist_ok=True)
    labels = ["missed, " + f for f in FORMS] + ["missed, not clean", "false division", "false division, not counted", "right division"]
    cols = (["sequence", "split", "ref divisions", "found", "runs on", "one linked", "both loose", "not clean",
             "tracker divisions", "right", "false", "unrecorded-looking", "outside", "false counted by the taxonomy",
             "events"] + labels + ["none", "in doubt", "not found reached", "false reached", "false counted reached"])
    rows, pool = [], []
    for w in wells:
        evs, D = ctc_events(w)
        _, res = base_of(w)
        split = "train" if w[:-1].endswith("01") else "test"
        for e in evs:
            e["split"] = split
        pool += evs
        R, Tk = D["reference"], D["tracker"]
        sure = [e for e in evs if not e["div"]["doubt"]]
        lab = Counter(e["div"]["label"] for e in sure)
        reached_ref = {m for e in evs for m, v in e["div"]["reference"].items() if v["form"] in FORMS}
        reached_false = {m for e in evs for m, v in e["div"]["tracker"].items() if v["status"] == "false"}
        counted = {int(x[4]) for x in res["link"] if x[0] == "false division"}          # tracker mothers
        row = {"sequence": w[:-1], "split": split, "ref divisions": len(R),
               "found": sum(v["status"] == "found" for v in R.values()),
               **{f: sum(v["form"] == f for v in R.values()) for f in FORMS},
               "not clean": sum(v["form"] == "not clean" for v in R.values()),
               "tracker divisions": len(Tk), **{k: sum(v["status"] == k for v in Tk.values()) for k in ("right", "false", "unrecorded-looking", "outside")},
               "false counted by the taxonomy": sum(1 for m, v in Tk.items() if v["status"] == "false" and m in counted),
               "events": len(evs), **{k: lab[k] for k in labels}, "none": lab["none"] + lab["division outside"],
               "in doubt": len(evs) - len(sure),
               "not found reached": f"{len(reached_ref)} of {sum(v['form'] in FORMS for v in R.values())}",
               "false reached": f"{len(reached_false)} of {sum(v['status'] == 'false' for v in Tk.values())}",
               "false counted reached": sum(1 for m in reached_false if int(m) in counted)}
        rows.append(row)
        print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    (a.out / "pool.json").write_text(json.dumps(pool, default=list))
    (a.out / "table.tsv").write_text("\t".join(cols) + "\n" + "".join("\t".join(str(r[c]) for c in cols) + "\n" for r in rows))
    print(f"{len(pool)} events -> {a.out / 'pool.json'}; {a.out / 'table.tsv'}")


def pool(a):
    """Every event of other collections' trackings (2026-11-27: DNN, DeepSea, cut toiam, bTrack) with targets and
    division labels as ctc_events gives them: --tracking <name>=<events dir> ... (cards found by name)."""
    a.out.mkdir(parents=True, exist_ok=True)
    out = []
    for spec in a.tracking:
        w, ed = spec.split("=", 1)
        try:
            evs, D = ctc_events(w, ed)
        except Exception as ex:          # a tracking that cannot be scored is left out and named
            print(f"{w}: left out ({type(ex).__name__}: {ex})", flush=True)
            continue
        for e in evs:
            e["split"] = a.split
            e["collection"] = card_of(w).dataset
        out += evs
        print(f"{w}: {len(evs)} events, " + ", ".join(f"{k} {v}" for k, v in Counter(e['kind'] for e in evs).most_common()), flush=True)
    (a.out / f"pool_{a.split}.json").write_text(json.dumps(out, default=list))
    print(f"{len(out)} events -> {a.out / f'pool_{a.split}.json'}")


def pick(a):
    """A case set drawn from pools (2026-11-27): per kind up to its quota (kind=n), at most --per-seq cases of one
    kind from one sequence (then filled past that cap when a kind is rare), events in doubt left out, and controls
    only where no false division of the tracker is there (label none or right division: a "control" holding a false
    division the taxonomy does not count is not a control)."""
    rng = random.Random(a.seed)
    pool = [e for f in a.pool for e in json.loads(Path(f).read_text())]
    if a.split:
        pool = [e for e in pool if e.get("split") == a.split]
    pool = [e for e in pool if not e.get("div", {}).get("doubt")]
    pool = [e for e in pool if not (e["kind"] in ("control", "near_only") and e.get("div", {}).get("label", "none") not in ("none", "right division"))]
    quota = dict((k.rsplit("=", 1)[0], int(k.rsplit("=", 1)[1])) for k in a.quota)
    cases = []
    for kind, n in quota.items():
        cand = [c for c in pool if c["kind"] == kind]
        rng.shuffle(cand)
        if kind == "control":        # controls on a right division first, where there are any
            cand.sort(key=lambda c: c.get("div", {}).get("label") != "right division")
        per, pick_ = Counter(), []
        for c in cand:
            if len(pick_) >= n:
                break
            if per[c["well"]] < a.per_seq:
                pick_.append(c); per[c["well"]] += 1
        for c in cand:
            if len(pick_) >= n:
                break
            if c not in pick_:
                pick_.append(c)
        cases += pick_
        print(f"{kind}: {len(cand)} available, picked {len(pick_)} from {len({c['well'] for c in pick_})} sequences")
    rng.shuffle(cases)
    for c in cases:
        c.pop("pure", None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cases, indent=1, default=list))
    print(f"{len(cases)} cases, division labels {dict(Counter(c.get('div', {}).get('label') for c in cases))} -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("test"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-kind", type=int, default=30); p.add_argument("--controls", type=int, default=20); p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("train"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=1600); p.add_argument("--seed", type=int, default=2)
    p = sub.add_parser("relabel"); p.add_argument("--cases", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--events", help="events name (default alarm10 for training wells, alarm10w25 for test wells)")
    p.add_argument("--runs", nargs="*", type=Path, default=[], help="episode folders (<run>/<case>/trajectory.json) to count clean episodes in")
    p = sub.add_parser("ctc"); p.add_argument("--out", type=Path, required=True); p.add_argument("--only", nargs="*")
    p = sub.add_parser("pool"); p.add_argument("--out", type=Path, required=True); p.add_argument("--split", required=True)
    p.add_argument("--tracking", nargs="+", required=True)
    p = sub.add_parser("pick"); p.add_argument("--pool", nargs="+", required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quota", nargs="+", required=True, help="kind=n ..."); p.add_argument("--per-seq", type=int, default=5)
    p.add_argument("--split", default=""); p.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    {"test": test, "train": train, "relabel": relabel, "ctc": ctc, "pool": pool, "pick": pick}[a.cmd](a)
