"""Composing answers over a whole stretch of a sequence (L3): every event's whole chain (root window and continuations,
applied in order, with the hold and motion rules) is put together with all others on the tracker's graph
(harness.merge), and the resulting tracking is compared with the reference over the full field and every frame of the
stretch, as errors by cause (harness.eval.taxonomy), next to the tracker's own. With no answers the composed tracking
is the tracker's own, which is the baseline. How faithfully the composition keeps each chain's own labels is
reported too (harness.eval.fidelity). With --reseg, cells the answers drew boxes around are redrawn by SAM2
(harness.reseg); --oracle_boxes puts the reference's boxes into the answers first (harness.eval.oracle).
"""
import json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, tifffile

from ..chain import motion_check, replay
from ..data import seg_of
from ..merge import merge
from .. import config as cfg
from . import taxonomy
from .fidelity import fidelity
from ..parallel import pmap

KINDS = taxonomy.SEG_KINDS + taxonomy.LINK_KINDS


def chains(run_dirs, f0, f1):
    """Every event's rows (root first, continuations as asked) of chains that overlap f0..f1."""
    by = {}
    for d in run_dirs:
        for r in map(json.loads, (d / "results.jsonl").read_text().splitlines()):
            by.setdefault(r["event"], []).append(r)
    return [rows for rows in by.values()
            if min(r["frames"][0] for r in rows) <= f1 and max(r["frames"][-1] for r in rows) >= f0]


def held(rows):
    """The event-level rules that leave the tracker's labels: a root answer with a needs_review note (policy
    apply.hold_needs_review) or a pure relabelling that makes trajectories rougher (apply.motion_check)."""
    pol = cfg.policy()
    r0 = rows[0]
    if r0.get("needs_review") and pol.get("apply.hold_needs_review"):
        return True
    if len(rows) == 1 and pol.get("apply.motion_check"):
        seg = seg_of(r0["crop"])
        fn, _, _, _ = replay(rows, r0["crop"], r0["t"])
        mc = motion_check(r0, seg, {f: fn(f) for f in r0["frames"]})
        if mc and not mc["accept"]:
            return True
    return False


def division_check(rows):
    """Policy apply.division_check: <threshold> (off without it). A root answer that denies a division of the tracker
    which the division screen (<workspace>/division_screen.json, harness.prompt.screen_scores) rates at least that
    likely real loses the rows and spurious entries that hold a track of the family: the tracker's division stands, the
    rest of the answer counts. An answer that writes the division out is left as it is. Like the motion check, a
    plausibility rule from evidence the answer did not come from."""
    tau = cfg.policy().get("apply.division_check", None)
    if not tau:
        return rows
    from ..answer import _rows, row_no
    from ..data import track_parents
    from ..prompt import screen_scores
    score, par = screen_scores(), track_parents()
    out = []
    for r in rows:
        ans = r.get("answer")
        if not score or r.get("settled") or not ans or not (ans.get("cells") or ans.get("spurious")):
            out.append(r)
            continue
        letter = {int(k): v for k, v in r["letter"].items()}
        kids = {}
        for l, p_ in par.items():
            if l in letter and p_ in letter:
                kids.setdefault(p_, []).append(l)
        cells = ans.get("cells") or []
        held_ = [set().union(*[set(t.replace("*", "").split("+")) - {"?", "-"} for t in str(c.get("masks", "")).split()] or [set()]) for c in cells]
        gone = set()
        for m, ds in kids.items():
            if len(ds) < 2 or score.get(m, 0.0) < tau:
                continue
            fam = {letter[m], *(letter[d] for d in ds)}
            if not any(L & fam for L in held_) and not any(str(x.get("mask")) in fam for x in ans.get("spurious") or []):
                continue                                   # the answer leaves the family out
            restated = False
            for i, L in enumerate(held_):                  # the mother's row, named as mother by rows holding two daughters
                if letter[m] in L:
                    js = [j for j, c in enumerate(cells) if row_no(c.get("mother")) == i + 1 and j != i]
                    restated |= sum(any(letter[d] in held_[j] for j in js) for d in ds) >= 2
            if not restated:
                gone |= fam
        if gone:
            keep = {i for i, L in enumerate(held_) if not L & gone}
            r = dict(r, answer=dict(ans, cells=_rows(cells, keep), spurious=[x for x in ans.get("spurious") or [] if str(x.get("mask")) not in gone]),
                     division_check=sorted(gone))
        out.append(r)
    return out


def _log(t0, what):
    """a progress line as each stage ends (stdout, flushed: a long composition is visibly alive and where it is)"""
    print(f"{time.strftime('%H:%M:%S')} compose: {what} ({time.time() - t0:.0f} s)", flush=True)


def compose(a):
    t0 = time.time()
    f0, f1 = a.frames
    frames = list(range(f0, f1 + 1))
    groups = [] if a.baseline else [division_check(g) for g in chains(a.runs, f0, f1)]
    _log(t0, f"{len(groups)} chains read")
    keep = pmap(held, groups, a.workers)   # processes: the replay is GIL-bound
    groups = [g for g, h in zip(groups, keep) if not h]
    _log(t0, f"replayed, {len(groups)} chains kept")
    if getattr(a, "oracle_boxes", None):
        from .oracle import with_boxes
        with ThreadPoolExecutor(a.workers) as ex:
            groups = list(ex.map(lambda g: [with_boxes(r, context=a.oracle_boxes == "context") for r in g], groups))
    rows = [r for g in groups for r in g]
    labels, rep, chain_objs = merge(groups, frames)
    _log(t0, f"merged over {len(frames)} frames")
    parents = rep.pop("parents")           # {track: the track it is a daughter of}
    rep["fidelity"] = fidelity(labels, chain_objs)
    _log(t0, "fidelity counted")
    if getattr(a, "reseg", False):
        from ..reseg import reseg
        labels, rr = reseg(labels, rep["prompts"])
        rep.update({f"reseg_{k}": v for k, v in rr.items()})
        _log(t0, "SAM2 redrawing done")
    rep["prompts"] = sum(len(v["boxes"]) for v in rep["prompts"].values())
    scored = cfg.card().reference is not None   # a new movie has no reference: compose only
    if scored:
        tax_before, tax_after = by_cause(frames, a.workers), by_cause(frames, a.workers, labels, parents)
    counts = lambda t: {k: t["summary"][k]["events"] for k in KINDS} | {"total": sum(t["summary"][k]["events"] for k in KINDS)}
    out = {"frames": [f0, f1], "answers": len(rows), "chains": len(groups), "runs": [str(d) for d in a.runs],
           "tracker": counts(tax_before) if scored else None, "composed": counts(tax_after) if scored else None,
           **{k: v for k, v in rep.items() if not isinstance(v, list)}}
    if scored:
        print(f"t{f0}-{f1}, {len(rows)} answers in {len(groups)} chains: errors by cause vs reference (full field, events)")
        for k in KINDS + ("total",):
            if k == "total" or out["tracker"][k] or out["composed"][k]:
                print(f"  {k:20s} tracker {out['tracker'][k]:5d}   composed {out['composed'][k]:5d}")
    else:
        print(f"t{f0}-{f1}, {len(rows)} answers in {len(groups)} chains (no reference: not scored)")
    fd = rep["fidelity"]
    print(f"  candidates {rep['candidates']} ({rep['made_candidates']} made), links {rep['candidate_links']}; kept {rep['kept']} ({rep['made_kept']} made), "
          f"linked {rep['links']}, tracks {rep['tracks']}; chains disagree on {rep['node_disagreements']} masks, {rep['link_disagreements']} links; "
          f"boxes {rep['prompts']}; {rep['evidence_s'] + rep['solve_s']:.0f} s (ILP {rep['ilp_s']} s)"
          + (f"; redrawn: {rep['reseg_tracks']} tracks in {rep['reseg_runs']} stretches ({rep['reseg_from_answer_box']} frames from an answer's box, {rep['reseg_negatives']} negative points), {rep['reseg_frames']} frames (empty, kept old: {rep['reseg_empty']})" if "reseg_tracks" in rep else ""))
    if cfg.policy().get("apply.division_check", None):
        print(f"  division check: {sum(1 for r in rows if r.get('division_check'))} answers lost their rows on a division the screen rates real")
    print(f"  fidelity: {fd['total']} differences from the chains' own labels in their crops and frames "
          f"({', '.join(f'{k} {v}' for k, v in fd['kinds'].items())}), in {fd['chains_differing']} of {len(fd['chains'])} chains")
    fa = fd["asserted"]
    print(f"  fidelity on asserted cells: {fa['total']} ({', '.join(f'{k} {v}' for k, v in fa['kinds'].items())}), "
          f"in {fa['chains_differing']} of {len(fd['chains'])} chains")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)))
    if getattr(a, "tax", None) and scored:
        Path(a.tax).parent.mkdir(parents=True, exist_ok=True)
        Path(a.tax).write_text(json.dumps({"summary": tax_after["summary"], **tax_after["res"]}, default=list))
    if a.save:
        save_ctc(labels, a.save, parents)
    return out


def _findings(job):
    f, trk, ref_path = job
    return taxonomy.frame_findings(f, trk, tifffile.imread(ref_path))


def by_cause(frames, workers, labels=None, parents=None):
    """Errors by cause of the tracker (labels None) or of a composed tracking (its labels and {track: parent}) over
    these frames, against the reference; {"res": taxonomy.classify result, "summary": taxonomy.summary} (what
    scripts/eval/error_taxonomy.py --out writes)."""
    card = cfg.card()
    ref_dir, trk_dir = card.gt(card.reference) / "SEG", card.gt() / "SEG"
    ref_par = taxonomy.parents(ref_dir.parent / "TRA" / "man_track.txt")
    if labels is None:
        found = pmap(taxonomy._findings_of_files, [(f, str(trk_dir), str(ref_dir)) for f in frames], workers)
        trk_par = taxonomy.parents(trk_dir.parent / "TRA" / "man_track.txt")
    else:
        found = pmap(_findings, [(f, labels[f], str(ref_dir / f"man_seg{f:03d}.tif")) for f in frames], workers)
        trk_par = parents
    res = taxonomy.classify_findings(found, ref_par, trk_par)
    return {"res": res, "summary": taxonomy.summary(res)}


def save_ctc(labels, d, parents=None):
    """The composed tracking in CTC layout: <d>/SEG/man_seg###.tif and <d>/TRA/man_track.txt (id, first frame, last
    frame, parent; parents: {track: the track it is a daughter of}, 0 without one)."""
    parents = parents or {}
    d = Path(d)
    (d / "SEG").mkdir(parents=True, exist_ok=True); (d / "TRA").mkdir(parents=True, exist_ok=True)
    span = {}
    for f in sorted(labels):
        lab = labels[f]
        assert lab.max() < 2**16
        tifffile.imwrite(d / "SEG" / f"man_seg{f:03d}.tif", lab.astype(np.uint16), compression="zlib")
        for i in np.unique(lab[lab > 0]).tolist():
            b, e = span.get(i, (f, f))
            span[i] = (min(b, f), max(e, f))
    (d / "TRA" / "man_track.txt").write_text("".join(f"{i} {b} {e} {parents.get(i, 0) if parents.get(i, 0) in span else 0}\n"
                                                     for i, (b, e) in sorted(span.items())))
