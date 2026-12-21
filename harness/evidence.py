"""Evidence for composing chains (L0): what every chain says about the masks (nodes) and links (edges) of one graph.

A chain's say is read off its own labels, the ones the event path scores (harness.chain.replay over the frames it
answered, plus one frame on each side, where harness.answer.corrected carries the window's cells on). Nothing is
re-derived from the answer text, so composing one chain alone gives back exactly what the event path scored.

Candidates (nodes) in a frame are the tracker's masks and every mask a chain made (divided, joined, moved, added),
the same pixels from several chains being one node. A cell a chain drew only from masks mostly outside its crop is
no candidate (the window cannot tell, as harness.data.cut_by_crop). A chain *sees* a node when the node's frame is in
its frames or next to them and at least half the node lies in its crop; it *owns* it when the frame is one it
answered. A label of the chain *matches* the candidate with the highest IoU with it (inside the crop), when that IoU
is at least compose.match_iou.

Opinions, +1 / -1 / 0 (no say), of a chain:
  node   +1  owned, matching a label the chain asserts (a cell an answer listed, or a label differing from the tracker's)
         -1  owned, a tracker mask the chain left empty (called not a cell, or a partial mask moved away), or at least
             half of it covered by labels the chain asserts in another shape (divided, joined)
          0  otherwise: a tracker mask the chain did not touch is no vote for it
  edge   +1  both ends seen and matching the same label, consecutive in the chain's labels, at least one end asserted
             or frames between them (a link over frames only where the chain has no mask of the cell in them)
         -1  both ends owned, matching different labels in successive frames, at least one asserted. Beyond its
             frames a chain only says where a cell goes on: corrected() stops a rename that would collide in the crop,
             which is no say against the tracker's link there.
The tracker votes +eps (compose.tracker_weight) for its own masks and for its own links (successive masks of one
tracker id; a made mask carries the tracker id it shares a majority both ways with).

Divisions. A chain's labels come with its lineage (Chain.parents: the "mother" statements of its answers); the
tracker's is its man_track.txt. A parent link is a link like any other, from the mother's last mask to the daughter's
first: the chain's (the tracker's) own link, and for a chain the two ends count as the same label, so it votes +1 for
it where it would vote -1 between two unrelated labels. A node *divides* where a source states two or more daughters
for it (Evidence.div); only there may the composition give a node more than one link out. A chain's say on it:
  division  +1  the chain's label at the node is a mother with two or more daughters, an end asserted
            -1  the node and the next frame owned, the chain's label at the node asserted and no mother at all (the
                answer listed the cell, and a listed cell's row is its whole story; a mother with one daughter in
                the chain's view has no say, her other daughter may lie outside it)
and the tracker +eps where its own track divides.

  ev = evidence(chains, frames)     chains: [[rows of one event, root first]]  (held chains left out by the caller)
"""
from dataclasses import dataclass, field
import numpy as np, tifffile

from . import config as cfg
from .answer import apply, kept, scoped, corrected, to_int, as_int
from .data import FnSeg, seg_of, cut_by_crop, track_parents
from .parallel import pmap


@dataclass
class Chain:
    event: str
    crop: tuple
    frames: list                 # frames answered (owned)
    labels: dict                 # frame -> crop labels (int64), answered frames and one on each side
    asserted: dict               # frame -> set of labels the chain asserts there
    blind: dict = field(default_factory=dict)   # frame -> labels made only of masks mostly outside the crop
    boxes: dict = field(default_factory=dict)   # label -> {frame: (y0, x0, y1, x1) in the full frame}: outline wrong there
    anchors: dict = field(default_factory=dict)  # label -> [frame]: one tracker mask of its own, unboxed: outline right
    parents: dict = field(default_factory=dict)  # label -> its mother's label, as the answers stated
    focus: set = field(default_factory=set)      # the labels its windows were flagged for (a root window's are tracker ids)

    def margin(self, f):
        """How many frames the chain saw on the nearer side of frame f: more context, more say."""
        return max(0.0, min(f - self.frames[0], self.frames[-1] - f))


def chain_of(rows):
    """One event's rows -> Chain, its labels exactly as harness.chain.replay leaves them."""
    rows = [r for r in rows if not r.get("discarded")]
    r0 = rows[0]
    crop = tuple(r0["crop"])
    raw = seg_of(crop)
    y0, x0 = crop[:2]
    fn, listed, blind, per_row = raw, {}, {}, []
    for r in rows:
        prev = FnSeg(fn) if fn is not raw else raw
        said, _, ext = apply(scoped(r), r, prev, r.get("t", r0["t"]))
        out = kept(said, r)
        fn = corrected(fn, out, ext, r["frames"])
        labs, anc = {}, {}
        for f in r["frames"]:
            labs[f] = as_int(said[f][0])                     # where the row saw its cells: to find their final labels
            if f not in out:                                 # a planned window's settled frames: the window before
                continue                                     # decided them (a mother that ends there keeps her daughters)
            listed.setdefault(f, set()).update(to_int(c) for c in ext["ids"])
            for cid, (kind, ls) in out[f][1].items():
                ci = to_int(cid)
                if ls and all(cut_by_crop(f, l, int((prev(f) == l).sum())) for l in ls):
                    blind.setdefault(f, set()).add(ci)       # a cell drawn only from masks the crop cuts off
                if kind == "mask" and len(ls) == 1:          # the cell is one tracker mask, untouched: an anchor
                    m = labs[f] == ci
                    u = np.unique(raw(f)[m])
                    if len(u) == 1 and u[0] and m.sum() == (raw(f) == u[0]).sum():
                        anc.setdefault(ci, set()).add(f)
        bx = {to_int(cid): {f: (b[0] + y0, b[1] + x0, b[2] + y0, b[3] + x0) for f, b in b_.items() if f in out or not r.get("planned")}
              for cid, b_ in ext["boxes"].items() if b_}
        per_row.append((labs, bx, anc, {to_int(d): to_int(m) for d, m in ext["parents"].items()}))
    frames = sorted({f for r in rows for f in r["frames"]})
    n = cfg.card().n_frames
    seen = [f for f in (frames[0] - 1, *frames, frames[-1] + 1) if 0 <= f < n]
    labels = {f: np.asarray(fn(f), np.int64) for f in seen}
    asserted = {}
    for f in frames:
        L, T = labels[f], raw(f)
        asserted[f] = (listed.get(f, set()) | set(np.unique(L[L != T]).tolist())) - {0} - blind.get(f, set())
    # boxes, anchors and the mother of a row's cell go to the label the cell carries in the chain's final labels
    boxes, anchors, parents = {}, {}, {}
    def final(labs, ci):
        for f, L in labs.items():
            v = labels[f][L == ci]
            v = v[v > 0]
            if v.size:
                u, n = np.unique(v, return_counts=True)
                return int(u[np.argmax(n)])
    for labs, bx, anc, par in per_row:
        for ci, b in bx.items():
            v = final(labs, ci)
            if v is not None:
                boxes.setdefault(v, {}).update(b)
        for ci, fr in anc.items():
            v = final(labs, ci)
            if v is not None:
                anchors.setdefault(v, set()).update(fr)
        for d, m in par.items():                 # a later window's statement about the same cell replaces an earlier one
            vd, vm = final(labs, d), final(labs, m)
            if vd is not None and vm is not None and vd != vm:
                parents[vd] = vm
    anchors = {v: sorted(fr - set(boxes.get(v, {}))) for v, fr in anchors.items()}
    focus = {int(k) for r in rows for k, v in r["letter"].items() if v in set(r.get("focus_letters") or ())}
    return Chain(r0["event"], crop, frames, labels, asserted, blind, boxes, anchors, parents, focus)


@dataclass
class Evidence:
    frames: list
    shape: tuple
    node_frame: list = field(default_factory=list)    # node -> frame
    node_pix: list = field(default_factory=list)      # node -> flat pixel indices in the full frame
    node_tid: list = field(default_factory=list)      # node -> tracker id it is (or carries), 0 for none
    node_made: list = field(default_factory=list)     # node -> True when a chain made it
    node_ops: list = field(default_factory=list)      # node -> [(chain, +1/-1)]
    edges: dict = field(default_factory=dict)         # (a, b) -> {"tracker": bool, "ops": [(chain, +1/-1)]}
    div: dict = field(default_factory=dict)           # node a source says divides -> {"tracker": bool, "ops": [(chain, +1/-1)], "n": daughters stated at most}
    chains: list = field(default_factory=list)
    lid: dict = field(default_factory=dict)           # (chain, node) -> (the chain's label it matches, asserted)


def evidence(chains, frames, workers=16):
    from concurrent.futures import ThreadPoolExecutor
    pol, card = cfg.policy(), cfg.card()
    tau = pol.get("compose.match_iou", 0.6)
    chs = pmap(chain_of, chains, workers)   # processes: the replay is GIL-bound
    fs = set(frames)
    first = tifffile.imread(card.gt() / "SEG" / f"man_seg{frames[0]:03d}.tif")
    H, W = first.shape
    ev = Evidence(list(frames), (H, W), chains=chs)
    by_frame = {}
    for i, c in enumerate(chs):
        for f in c.labels:
            if f in fs:
                by_frame.setdefault(f, []).append(i)
    lid = ev.lid
    occ = {}                         # (chain, label) -> {frame: [nodes]}

    def add(f, pix, tid, made):
        ev.node_frame.append(f); ev.node_pix.append(pix); ev.node_tid.append(tid); ev.node_made.append(made); ev.node_ops.append([])
        return len(ev.node_frame) - 1

    def read(f):
        T = tifffile.imread(card.gt() / "SEG" / f"man_seg{f:03d}.tif").astype(np.int64)
        flat = T.ravel()
        order = np.argsort(flat, kind="stable")
        vals, starts = np.unique(flat[order], return_index=True)
        ends = list(starts[1:]) + [len(flat)]
        return T, {int(v): order[a:b].astype(np.int64) for v, a, b in zip(vals, starts, ends) if v}

    with ThreadPoolExecutor(4) as ex:
        tracker_frames = ex.map(read, frames)
        for f, (T, masks) in zip(frames, tracker_frames):
            node_of = {k: add(f, pix, k, False) for k, pix in masks.items()}
            masks = {k: len(p) for k, p in masks.items()}
            made_key = {}
            # masks the chains made in this frame
            for i in by_frame.get(f, []):
                c = chs[i]
                if f not in c.asserted:
                    continue
                y0, x0, y1, x1 = c.crop
                L, Tc = c.labels[f], T[y0:y1, x0:x1]
                for v in np.unique(L):
                    if not v:
                        continue
                    yy, xx = np.nonzero(L == v)
                    under = np.unique(Tc[yy, xx])
                    if len(under) == 1 and under[0] and len(yy) == int((Tc == under[0]).sum()):
                        continue                                   # a tracker mask (its part in the crop), maybe renamed
                    if v in c.blind.get(f, ()):
                        continue                                   # made of masks mostly outside the crop: cannot tell
                    pix = np.sort((yy + y0) * W + (xx + x0))
                    key = pix.tobytes()
                    if key not in made_key:
                        tk, cnt = np.unique(T.ravel()[pix], return_counts=True)
                        tid = 0
                        for k, n in zip(tk.tolist(), cnt.tolist()):
                            if k and n >= 0.5 * len(pix) and n >= 0.5 * masks[k]:
                                tid = k
                        made_key[key] = add(f, pix, tid, True)
            made_nodes = list(made_key.values())
            # what each chain that sees this frame says about the nodes in its crop
            for i in by_frame.get(f, []):
                c = chs[i]
                owned = f in c.asserted
                y0, x0, y1, x1 = c.crop
                L = c.labels[f]
                Tc = T[y0:y1, x0:x1]
                A = c.asserted.get(f, set())
                lab_area = dict(zip(*[a.tolist() for a in np.unique(L, return_counts=True)]))
                # every tracker mask against the chain's labels at once: (tracker id, label) -> pixels
                m = Tc > 0
                pairs, pc = np.unique(np.stack([Tc[m], L[m]]), axis=1, return_counts=True)
                table = {}
                for k, v, n in zip(pairs[0].tolist(), pairs[1].tolist(), pc.tolist()):
                    table.setdefault(k, {})[v] = n
                cands = [(node_of[k], tab) for k, tab in table.items() if sum(tab.values()) >= 0.5 * masks[k]]
                for nd in made_nodes:
                    p = ev.node_pix[nd]
                    yy, xx = p // W, p % W
                    inside = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
                    if inside.sum() >= 0.5 * len(p):
                        u, cnt = np.unique(L[yy[inside] - y0, xx[inside] - x0], return_counts=True)
                        cands.append((nd, dict(zip(u.tolist(), cnt.tolist()))))
                read = []
                for nd, tab in cands:
                    area = sum(tab.values())
                    v, inter = max(((v, n) for v, n in tab.items() if v), key=lambda x: x[1], default=(0, 0))
                    read.append((nd, tab, area, v, inter / (area + lab_area.get(v, 0) - inter) if v else 0.0))
                best = {}                                  # a label matches its best candidate only
                for nd, _, _, v, iou in read:
                    if v and iou >= tau and iou > best.get(v, (0.0,))[0]:
                        best[v] = (iou, nd)
                for nd, tab, area, v, iou in read:
                    if v and best.get(v, (0, None))[1] != nd:
                        iou = 0.0
                    if v and iou >= tau:
                        lid[(i, nd)] = (v, v in A)
                        occ.setdefault((i, v), {}).setdefault(f, []).append(nd)
                    if not owned:
                        continue
                    if v and iou >= tau:
                        op = 1 if v in A else 0
                    elif not ev.node_made[nd] and tab.get(0, 0) >= 0.5 * area:
                        op = -1
                    elif sum(n for u, n in tab.items() if u in A) >= 0.5 * area:
                        op = -1
                    else:
                        op = 0
                    if op:
                        ev.node_ops[nd].append((i, op))

    # candidate edges: the chains' own links and the tracker's
    edges = ev.edges
    for (i, v), byf in occ.items():
        fr = sorted(byf)
        L = chs[i].labels
        for f, g in zip(fr, fr[1:]):
            # a link over frames only where the chain has no mask of the cell in them (not where the cell's mask
            # merely lies mostly outside the crop for a frame: there the tracker's links carry it)
            if any(h not in L or (L[h] == v).any() for h in range(f + 1, g)):
                continue
            for a in byf[f]:
                for b in byf[g]:
                    edges.setdefault((a, b), {"tracker": False, "ops": [], "chain": set()})["chain"].add(i)
    # a chain's parent links: the mother's last mask to the daughter's first, with no mask of either in between
    mothers = {}                     # (chain, mother label) -> {the mother's last node: [daughter labels linked from it]}
    for i, c in enumerate(chs):
        L = c.labels
        for d, m in c.parents.items():
            bm, bd = occ.get((i, m)), occ.get((i, d))
            if not bm or not bd:
                continue
            f, g = max(bm), min(bd)
            if f >= g or any(h not in L or (L[h] == m).any() or (L[h] == d).any() for h in range(f + 1, g)):
                continue
            for a in bm[f]:
                mothers.setdefault((i, m), {}).setdefault(a, []).append(d)
                for b in bd[g]:
                    edges.setdefault((a, b), {"tracker": False, "ops": [], "chain": set()})["chain"].add(i)
    by_tid = {}
    for nd, (f, t) in enumerate(zip(ev.node_frame, ev.node_tid)):
        if t:
            by_tid.setdefault(t, {}).setdefault(f, []).append(nd)
    for t, byf in by_tid.items():
        fr = sorted(byf)
        for f, g in zip(fr, fr[1:]):
            for a in byf[f]:
                for b in byf[g]:
                    edges.setdefault((a, b), {"tracker": False, "ops": [], "chain": set()})["tracker"] = True
    # the tracker's parent links, and the nodes where its tracks divide
    div, kids = ev.div, {}
    for t, p in track_parents().items():
        if t in by_tid and p in by_tid and max(by_tid[p]) < min(by_tid[t]):
            kids.setdefault(p, []).append(t)
    family = {}                      # the tracker's dividing node -> (the ids of mother and daughters, the daughters' first nodes)
    for p, ts in kids.items():
        f = max(by_tid[p])
        for a in by_tid[p][f]:
            for t in ts:
                for b in by_tid[t][min(by_tid[t])]:
                    edges.setdefault((a, b), {"tracker": False, "ops": [], "chain": set()})["tracker"] = True
            if len(ts) >= 2:
                div[a] = {"tracker": True, "ops": [], "n": len(ts)}
                family[a] = ({p, *ts}, [b for t in ts for b in by_tid[t][min(by_tid[t])]])
    for (i, m), last in mothers.items():
        for a, ds in last.items():
            if len(ds) >= 2:
                e = div.setdefault(a, {"tracker": False, "ops": [], "n": 2})
                e["n"] = max(e["n"], len(ds))
                if lid[(i, a)][1] or any(d in chs[i].asserted.get(min(occ[(i, d)]), ()) for d in ds):
                    e["ops"].append((i, 1))
    seen_by = {}
    for (i, nd) in lid:
        seen_by.setdefault(nd, set()).add(i)
    for (a, b), e in edges.items():
        f, g = ev.node_frame[a], ev.node_frame[b]
        for i in seen_by.get(a, set()) & seen_by.get(b, set()):
            c = chs[i]
            if f not in c.asserted and g not in c.asserted:
                continue
            (va, sa), (vb, sb) = lid[(i, a)], lid[(i, b)]
            if not (sa or sb or g > f + 1):    # a link over frames the chain emptied is its say too
                continue
            same = va == vb or c.parents.get(vb) == va     # one label, or a mother and her daughter
            if same and i in e["chain"]:
                e["ops"].append((i, 1))
            elif not same and g == f + 1 and f in c.asserted and g in c.asserted:
                # beyond its frames a chain's labels only say where a cell goes on (harness.answer.corrected
                # stops a rename that would collide in its crop): no say against the tracker's links there
                e["ops"].append((i, -1))
    for a, e in div.items():           # chains that listed the cell at a node said to divide, without two daughters
        f = ev.node_frame[a]
        for i in seen_by.get(a, set()):
            c = chs[i]
            v, asserted = lid[(i, a)]
            if asserted and f in c.asserted and f + 1 in c.asserted and v not in c.parents.values():
                e["ops"].append((i, -1))
    # compose.silent_division (default 0: no say): a chain flagged for a track of a division the tracker made, that
    # answered the frames of the mother's last mask and of the daughters' first ones and listed none of the family,
    # left the division as it is. Under answer.divisions: changed that is how an answer says the division is right, so
    # it may count as a vote for it and for its parent links, like a division written out; without it one window that
    # denies a division outvotes the tracker (+eps) however many windows left it alone.
    silent = pol.get("compose.silent_division", 0.0)
    if silent:
        for a, (ids, firsts) in family.items():
            f = ev.node_frame[a]
            for i in seen_by.get(a, set()):
                c = chs[i]
                if not (ids & c.focus) or f not in c.asserted or lid[(i, a)][1]:
                    continue
                if all((i, b) in lid and not lid[(i, b)][1] and ev.node_frame[b] in c.asserted for b in firsts):
                    div[a]["ops"].append((i, silent))
                    for b in firsts:
                        edges[(a, b)]["ops"].append((i, silent))
    return ev
