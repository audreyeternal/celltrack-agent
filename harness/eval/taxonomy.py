"""Tracking errors by cause (L3): segmentation errors (merge, split, miss, artifact) and linking errors (break,
wrong link), counted as events with a duration instead of once per frame.

Segmentation, per frame, by mask overlap (outline accuracy itself is not scored):
  a tracker mask t and a reference cell r are partners when t covers more than COVER of r, or more than COVER of t
  lies inside r. Then
    merge     one tracker mask has two or more reference partners (several cells drawn as one mask);
    split     one reference cell has two or more tracker partners (one cell drawn as several masks);
    miss      a reference cell without a partner (a cell nobody drew);
    artifact  a tracker mask without a partner (a mask where the reference has no cell).
  A cell with exactly one partner, which has no other partner, is a clean match.
Events: the same finding on consecutive frames is one event (merge keyed by its set of reference cells, split and
miss by the reference cell, artifact by the tracker mask), reported with its length in frames.

Linking, on clean matches only: for each reference cell, consecutive clean frames f1 < f2 form a reference link;
its tracker ids t1, t2 should be equal. Otherwise
    wrong link  t1 goes on to another reference cell at f2, or t2 came from another reference cell at f1
                (the identity jumped between cells; an exchange of two cells is two wrong links);
    break       neither: the tracker ended t1 and started t2 on the same cell (one track cut in two).
    false division  t2's tracker parent is t1: the tracker divided a cell the reference does not divide.
  Divisions (parents from the reference's and the tracker's man_track.txt): a reference daughter d of parent p forms a
  link from p's last clean frame before d's first clean frame to that frame; it is right when the tracker's id on d
  is the id on p or a tracker daughter of it, else
    missed division  the reference divides here, the tracker does not connect the daughter to its mother.
  Each linking error carries its gap, the number of frames between f1 and f2: 0 is a pure linking error, more is a
  track interrupted by missed frames. Such an interruption is one error: the misses inside its gap are not counted
  again as miss events. Miss events are what is left: missed frames the tracker bridged with the same id, a track
  lost for good, a cell found late, a cell never drawn.
  A link whose gap holds a merge or split of the cell is seg-induced: reported apart, not a linking error, so one
  segmentation mistake is not counted twice.
Objects whose centroid lies within EDGE_PX of the image edge are not counted (as in harness.eval.score).

A sparse point reference (sparse=True; e.g. benchmark/mdck: a small marker on some of the cells, the rest of the field without
annotation) is matched by the same rule: the mask that covers more than COVER of a marker is that cell's partner. What
it can and cannot show:
    miss, break, wrong link, false and missed division   as above, for the annotated cells;
    merge     only between annotated cells (a merge with a cell nobody annotated is not seen);
    split     never (one marker lies in one mask);
    artifact  not counted: a mask without a partner may be a cell nobody annotated.
  A tracker id that jumps to or from a cell without annotation is not seen as a jump and counts as a break, so break and
  wrong link are best read together there.
"""
from collections import defaultdict
import numpy as np

COVER, EDGE_PX = 0.5, 10
SEG_KINDS = ("merge", "split", "miss", "artifact")
LINK_KINDS = ("break", "wrong link", "false division", "missed division")


def parents(man_track):
    """{id: parent id} of a CTC man_track.txt (parent 0 = none); {} when the file does not exist."""
    from pathlib import Path
    p = Path(man_track)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().split("\n"):
        if line.strip():
            i, _, _, par = map(int, line.split())
            if par:
                out[i] = par
    return out


def _objects(lab):
    """id -> (centroid y, centroid x, area) of a label image."""
    ids, inv, area = np.unique(lab.ravel(), return_inverse=True, return_counts=True)
    ys, xs = np.indices(lab.shape)
    sy = np.bincount(inv, ys.ravel()); sx = np.bincount(inv, xs.ravel())
    return {int(i): (sy[k] / area[k], sx[k] / area[k], int(area[k])) for k, i in enumerate(ids) if i}


def frame_partners(trk, ref):
    """Partner lists of one frame: (objects of trk, objects of ref, {t: [r]}, {r: [t]})."""
    ot, orf = _objects(trk), _objects(ref)
    m = (trk > 0) & (ref > 0)
    key = trk[m].astype(np.int64) << 32 | ref[m].astype(np.int64)
    k, n = np.unique(key, return_counts=True)
    t_of, r_of = defaultdict(list), defaultdict(list)
    for kk, nn in zip(k.tolist(), n.tolist()):
        t, r = kk >> 32, kk & 0xFFFFFFFF
        if nn > COVER * orf[r][2] or nn > COVER * ot[t][2]:
            t_of[t].append(r); r_of[r].append(t)
    return ot, orf, t_of, r_of


def _runs(fs):
    """Sorted frames -> [(first, last)] of consecutive runs."""
    out = []
    for f in fs:
        if out and out[-1][1] == f - 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [tuple(x) for x in out]


def frame_findings(f, trk, ref):
    """What classify needs from one frame: (frame, shape, tracker objects, reference objects, {t: [r]}, {r: [t]})."""
    ot, orf, t_of, r_of = frame_partners(trk, ref)
    return f, ref.shape, ot, orf, dict(t_of), dict(r_of)


def _findings_of_files(job):
    f, seg_dir, ref_dir, *ref_name = job        # ref_name: the reference's file prefix, when it is not man_seg
    import tifffile
    return frame_findings(f, tifffile.imread(f"{seg_dir}/man_seg{f:03d}.tif"),
                          tifffile.imread(f"{ref_dir}/{ref_name[0] if ref_name else 'man_seg'}{f:03d}.tif"))


def classify_dirs(seg_dir, ref_dir, n, ref_parent=None, trk_parent=None, workers=16, ref_name="man_seg", sparse=False):
    """classify() of two CTC SEG folders (man_seg###.tif, frames 0..n-1), the frames read and matched in processes.
    A sparse point reference: ref_dir its TRA folder, ref_name="man_track", sparse=True."""
    from ..parallel import pmap
    found = pmap(_findings_of_files, [(f, str(seg_dir), str(ref_dir), ref_name) for f in range(n)], workers)
    return classify_findings(found, ref_parent, trk_parent, sparse)


def classify(frames, ref_parent=None, trk_parent=None):
    """frames: iterable of (frame, tracker labels, reference labels), in frame order; ref_parent, trk_parent:
    {id: parent id} of the reference and the tracker (empty or None: no divisions).
    -> {"seg": [(kind, key, first, last)], "link": [(kind, ref, f1, f2, t1, t2, gap)], "seg_induced": [...],
        "links": number of reference links evaluated, "clean": {ref: [(frame, tracker id)]}}
    A division link's ref is the daughter; its f1, t1 are on the mother."""
    return classify_findings((frame_findings(f, a, b) for f, a, b in frames), ref_parent, trk_parent)


def classify_findings(found, ref_parent=None, trk_parent=None, sparse=False, edge=None, skip=None):
    """classify() from per-frame findings (frame_findings), in frame order. sparse: the reference annotates only some
    of the cells, so a tracker mask without a partner is not an artifact (the module's text). edge: the border band in
    pixels for this call (default: the module's EDGE_PX).
    skip: {frame: reference ids whose segmentation is not judged in that frame}: a mother in her last frame, a daughter
    in her first (harness.agentic.score: the frame of a division counts to within one frame). Such a cell is there no
    miss and no split, and a mask that holds it and one judged cell is no merge event. Its links: a daughter's link to
    her mother is right when it is right read with those frames or without them (the mother's last clean match
    before, the daughter's first after), and a false division across such a frame (the mother's number running one
    frame on into a daughter, or a daughter's number starting one frame early on the mother) is the same division
    dated one frame off and no error. Everything else stays what it is: a tracker mask on such a cell is no artifact,
    a judged cell under the same mask is still a cell in a merge there (no clean match; a change of its number across
    that frame is seg-induced), and a clean match in such a frame is evidence like any other (a break right after a
    daughter's first frame is a break). With skip the result also has "clean_judged", the clean matches without
    those frames."""
    ref_parent, trk_parent, skip = ref_parent or {}, trk_parent or {}, skip or {}
    edge = EDGE_PX if edge is None else edge
    hits = defaultdict(list)            # (kind, key) -> frames
    clean = defaultdict(list)           # ref id -> [(frame, tracker id)]
    judged = defaultdict(list)          # the same without the frames of skip
    where = {}                          # frame -> {t: r} of the clean matches
    seg_r = defaultdict(set)            # ref id -> frames where it is in a merge or split
    for f, (h, w), ot, orf, t_of, r_of in found:
        inner = lambda o: edge <= o[0] <= h - edge and edge <= o[1] <= w - edge
        t2r, out = {}, skip.get(f, ())
        for t, rs in t_of.items():
            rs_in = sorted(r for r in rs if inner(orf[r]))
            if len(rs) >= 2 and rs_in:
                kept = [r for r in rs if r not in out]
                if len(kept) >= 2 and any(r not in out for r in rs_in):
                    hits[("merge", tuple(rs_in))].append(f)
                for r in kept:
                    seg_r[r].add(f)
        for r, o in orf.items():
            ts = r_of.get(r, [])
            if not inner(o):
                continue
            if not ts:
                if r not in out:
                    hits[("miss", r)].append(f)
            elif len(ts) >= 2:
                if r not in out:
                    hits[("split", r)].append(f); seg_r[r].add(f)
            elif len(t_of[ts[0]]) == 1:
                t2r[ts[0]] = r; clean[r].append((f, ts[0]))
                if r not in out:
                    judged[r].append((f, ts[0]))
        for t, o in ot.items():
            if t not in t_of and inner(o) and not sparse:
                hits[("artifact", t)].append(f)
        where[f] = t2r
    link, induced, n_links = [], [], 0
    absorbed = defaultdict(set)         # ref id -> missed frames inside the gap of one of its linking errors
    def record(ev, cells):
        f1, f2 = ev[2], ev[3]
        if any(g in seg_r[c] for c in cells for g in range(f1 + 1, f2)):
            induced.append(ev)
        else:
            link.append(ev)
            for c in cells:
                absorbed[c].update(range(f1 + 1, f2))
    for r, obs in clean.items():
        for (f1, t1), (f2, t2) in zip(obs, obs[1:]):
            n_links += 1
            if t1 == t2:
                continue
            if trk_parent.get(t2) == t1:
                kind = "false division"
                # the reference's division dated one frame off (skip): the mother's last frame taken by a daughter's
                # number, or a daughter's first frame still under the number her mother had
                if r in skip.get(f2, ()) or (r in skip.get(f1, ()) and t1 in {t for _, t in clean.get(ref_parent.get(r), [])[-2:]}):
                    continue
            else:
                jumped = where[f2].get(t1, r) != r or where[f1].get(t2, r) != r
                kind = "wrong link" if jumped else "break"
            record((kind, r, f1, f2, t1, t2, f2 - f1 - 1), [r])
        p = ref_parent.get(r)
        if p:
            reads = []                  # the daughter's link to her mother, read with the frames of skip and without
            for cl in ((clean, judged) if skip else (clean,)):
                if cl.get(r) and cl.get(p):
                    f2, t2 = cl[r][0]
                    before = [o for o in cl[p] if o[0] < f2]
                    if before:
                        f1, t1 = before[-1]
                        reads.append((t2 == t1 or trk_parent.get(t2) == t1, f1, f2, t1, t2))
            if reads:
                n_links += 1
                if not any(x[0] for x in reads):
                    _, f1, f2, t1, t2 = reads[0]
                    record(("missed division", r, f1, f2, t1, t2, f2 - f1 - 1), [r, p])
    seg = []
    for (kind, key), fs in hits.items():
        if kind == "miss":
            fs = [f for f in fs if f not in absorbed[key]]
        seg += [(kind, key, s, e) for s, e in _runs(fs)]
    return {"seg": seg, "link": link, "seg_induced": induced, "links": n_links, "clean": dict(clean)} | \
           ({"clean_judged": dict(judged)} if skip else {})


def summary(res):
    """Events and frames per kind; linking errors split into those with and without missed frames in between."""
    out = {}
    for k in SEG_KINDS:
        ev = [e for e in res["seg"] if e[0] == k]
        out[k] = {"events": len(ev), "frames": sum(e[3] - e[2] + 1 for e in ev)}
    for k in LINK_KINDS:
        ev = [e for e in res["link"] if e[0] == k]
        out[k] = {"events": len(ev), "no gap": sum(1 for e in ev if e[6] == 0),
                  "after missed frames": sum(1 for e in ev if e[6] > 0), "gap frames": sum(e[6] for e in ev)}
    out["seg-induced link changes"] = {"events": len(res["seg_induced"])}
    out["reference links evaluated"] = res["links"]
    return out
