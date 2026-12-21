"""What an episode's edits did, measured on the whole field: errors by cause (harness.eval.taxonomy) of the tracker
and of the edited tracking against the reference, and the difference.

Errors are compared as items that do not depend on track numbers, so that renaming a track neither fixes nor makes
one: a segmentation error per frame (merge and split and miss by the reference cells, artifact by the mask's place),
a linking error by its reference cell and its two frames. `fixed` are the tracker's items the edited tracking no
longer has, `introduced` the ones only it has. A case's target is fixed when none of its items is left.

Divisions (2026-11-26; a card whose cells divide, human.divides). classify() gives the taxonomy the reference's
parents and the tracking's (the tracker's man_track.txt, or the episode's State.parent), so that false division and
missed division are errors like the others. The frame of a division counts to within one frame (the user,
2026-11-26): for every reference division (a mother with two or more daughters) the mother in her last frame and
each daughter in her first frame are not judged (the taxonomy's skip): no miss, no split, no merge of the two, no
clean match there. Dated one frame early, a tracking differs from the reference in the mother's last frame alone
(two masks on one cell), one frame late in the daughters' first frame alone (one mask, or one mask and nothing, on
two cells); neither is then seen, and the daughters' links are judged from the frames on either side. Two frames off
is an error as before. A neighbour that shares a mask with such a cell in that frame stays a cell in a merge (it
gets no clean match from the rule). A card whose cells do not divide is classified exactly as before.

A reference parent with one child (CTC's way of writing a track that skipped frames) is no division: a daughter
link the tracker does not have there is counted as a break, not as a missed division.

The border band (edge_px): objects whose centre is within 10 px of the image edge are not counted, or within the
card's reference_border_px where the reference itself leaves a band out (the CTC sequences: 25 or 50 px).
"""
import pickle
import numpy as np, tifffile

from ..eval import taxonomy as T
from ..parallel import pmap


def _ref(card, f):
    return tifffile.imread(card.gt(card.reference) / "SEG" / f"man_seg{f:03d}.tif")


_lineage = {}


def divides(card):
    return bool(card.human.get("divides"))


def edge_px(card):
    """Pixels from the image edge within which an object's centre is not counted on this card: the taxonomy's 10, or
    the card's reference_border_px (a Cell Tracking Challenge reference has no cell that lies wholly in a border band
    of 25 or 50 px, so nothing there can be judged; scripts/ctc/score.py)."""
    return int(card.raw.get("reference_border_px", T.EDGE_PX))


def link_kinds(card):
    """The linking error kinds counted on this card."""
    return T.LINK_KINDS if divides(card) else ("break", "wrong link")


def lineage(card):
    """-> (reference parents {id: parent}, the tracker's parents, {frame: reference ids left out there}) of a card
    whose cells divide; ({}, {}, {}) otherwise."""
    if not divides(card):
        return {}, {}, {}
    key = (str(card.gt()), str(card.gt(card.reference)))
    if key not in _lineage:
        rows = [tuple(map(int, l.split())) for l in (card.gt(card.reference) / "TRA" / "man_track.txt").read_text().split("\n") if l.strip()]
        _lineage[key] = ({i: p for i, _, _, p in rows if p}, T.parents(card.gt() / "TRA" / "man_track.txt"), division_frames(rows))
    return _lineage[key]


def division_frames(rows):
    """rows of a reference man_track.txt [(id, first, last, parent)] -> {frame: reference ids not judged there}: for
    every division the mother in her last frame and each daughter in her first (the module's text)."""
    span = {i: (b, e) for i, b, e, _ in rows}
    kids = {}
    for i, _, _, p in rows:
        if p:
            kids.setdefault(p, []).append(i)
    skip = {}
    for p, ds in kids.items():
        if len(ds) < 2 or p not in span:      # one child is a track that skipped frames, not a division
            continue
        skip.setdefault(span[p][1], set()).add(p)
        for d in ds:
            skip.setdefault(span[d][0], set()).add(d)
    return skip


def classify(card, found, trk_parent=None):
    """harness.eval.taxonomy.classify_findings of a tracking of this card. trk_parent: the tracking's {daughter: mother}
    (default: the tracker's own); not used on a card whose cells do not divide."""
    if not divides(card):
        return T.classify_findings(found, edge=edge_px(card))
    ref_parent, own, skip = lineage(card)
    res = T.classify_findings(found, ref_parent, own if trk_parent is None else trk_parent, edge=edge_px(card), skip=skip)
    # a reference parent with one child is one cell whose track skipped frames and went on under a new number (CTC
    # writes it so), not a division: the tracker's two numbers there are a break
    n_kids = {}
    for d, m in ref_parent.items():
        n_kids[m] = n_kids.get(m, 0) + 1
    gap = lambda e: e[0] == "missed division" and n_kids.get(ref_parent.get(e[1]), 0) < 2
    for k in ("link", "seg_induced"):
        res[k] = [("break",) + tuple(e[1:]) if gap(e) else e for e in res[k]]
    return res


def base_findings(card, cache_dir, workers=16):
    """Per-frame findings of the tracker against the reference, for every frame (cached)."""
    p = cache_dir / f"{card.sequence}_findings.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    jobs = [(f, str(card.gt() / "SEG"), str(card.gt(card.reference) / "SEG")) for f in range(card.n_frames)]
    found = pmap(T._findings_of_files, jobs, workers)
    cache_dir.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(found))
    return found


def after_findings(state, base):
    """base with the frames the episode changed recomputed from the edited labels."""
    out = list(base)
    for f in state.changed_frames():
        out[f] = T.frame_findings(f, state.labels(f), _ref(state.card, f))
    return out


def items(found, res):
    """{item: description} of every error: ("seg", kind, key, frame) and ("link", kind, ref, f1, f2)."""
    by_f = {x[0]: x for x in found}
    out = {}
    for kind, key, s, e in res["seg"]:
        for f in range(s, e + 1):
            if kind == "artifact":
                o = by_f[f][2].get(key)
                k = (round(o[0]), round(o[1])) if o else key
                where = (o[1], o[0]) if o else None
            else:
                k = key
                r = key[0] if kind == "merge" else key
                o = by_f[f][3].get(r)
                where = (o[1], o[0]) if o else None
            out[("seg", kind, k, f)] = where
    for kind, r, f1, f2, t1, t2, gap in res["link"]:
        o = by_f[f2][3].get(r)
        out[("link", kind, r, f1, f2)] = (o[1], o[0]) if o else None
    return out


def events(its):
    """Items grouped into error events -> [(kind, first frame, last frame, (x, y))]: consecutive frames of one
    segmentation error are one event."""
    seg, out = {}, []
    for it, where in its.items():
        if it[0] == "seg":
            seg.setdefault(it[1:3], []).append((it[3], where))
        else:
            out.append((it[1], it[3], it[4], where))
    for (kind, _), fw in seg.items():
        fw.sort(key=lambda t: t[0])
        run = [fw[0]]
        for a in fw[1:] + [None]:
            if a is not None and a[0] == run[-1][0] + 1:
                run.append(a)
                continue
            out.append((kind, run[0][0], run[-1][0], run[0][1]))
            run = [a] if a is not None else []
    return sorted(out, key=lambda e: (e[1], e[0]))


def _artifact_events(evs, tol=12):
    """Single-frame artifact events at nearly the same place in consecutive frames are one event."""
    arts = sorted((e for e in evs if e[0] == "artifact"), key=lambda e: e[1])
    rest = [e for e in evs if e[0] != "artifact"]
    runs = []
    for e in arts:
        for r in runs:
            if r[-1][2] == e[1] - 1 and e[3] and r[-1][3] and np.hypot(e[3][0] - r[-1][3][0], e[3][1] - r[-1][3][1]) <= tol:
                r.append(e)
                break
        else:
            runs.append([e])
    return sorted(rest + [("artifact", r[0][1], r[-1][2], r[0][3]) for r in runs], key=lambda e: (e[1], e[0]))


_base_items = {}


def diff(base, base_res, state):
    """-> dict: counts by kind before and after, the fixed and the introduced error events."""
    after = after_findings(state, base)
    res = classify(state.card, after, state.parent)
    if id(base) not in _base_items:          # the tracker's items, once per well (base is cached by the caller)
        _base_items[id(base)] = items(base, base_res)
    ib, ia = _base_items[id(base)], items(after, res)
    fixed = _artifact_events(events({k: v for k, v in ib.items() if k not in ia}))
    intro = _artifact_events(events({k: v for k, v in ia.items() if k not in ib}))
    count = lambda r: {k: sum(1 for e in r["seg"] if e[0] == k) for k in T.SEG_KINDS} | \
                      {k: sum(1 for e in r["link"] if e[0] == k) for k in link_kinds(state.card)}
    cb, ca = count(base_res), count(res)
    return {"before": cb, "after": ca, "total_before": sum(cb.values()), "total_after": sum(ca.values()),
            "fixed": [list(e) for e in fixed], "introduced": [list(e) for e in intro], "items_after": ia}


def target_left(target, items_after, base):
    """How much of a case's target error the edited tracking still has: (items left, items it had)."""
    kind = target["kind"]
    if kind in T.SEG_KINDS:
        by_f = {x[0]: x for x in base}
        n = left = 0
        for f in range(target["first"], target["last"] + 1):
            n += 1
            if kind == "artifact":
                o = by_f[f][2].get(target["key"])
                k = (round(o[0]), round(o[1])) if o else target["key"]
            else:
                k = tuple(target["key"]) if kind == "merge" else target["key"]
            left += ("seg", kind, k, f) in items_after
        return left, n
    # a linking error is left while its reference cell still has a linking error across those frames
    r, f1, f2 = target["ref"], target["f1"], target["f2"]
    left = sum(1 for it in items_after if it[0] == "link" and it[2] == r and it[3] < f2 and it[4] > f1)
    return min(left, 1), 1
