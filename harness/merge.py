"""Composing chains into one tracking (L0): which candidate masks stay and which links join them, decided on the
evidence of harness.evidence by one integer programme; the tracks are read off the chosen links at the end, so no
identity is ever passed on from one answer to another.

The programme chooses nodes and links to maximise the summed opinions (a chain +-w per node or link it has a say on,
w = 1 plus up to 5% for frames seen around it; the tracker +compose.tracker_weight for its own masks and links), with
every node at most one link in and one out and two candidates sharing at least a tenth of the smaller one never both.
A node that the tracker or a chain says divides (harness.evidence, Evidence.div) has a division variable with opinions
of its own: chosen, the node may have as many links out as daughters were stated for it (out <= kept + (n - 1) x
division). No other node gets a second link out, so the composition makes no division that nobody stated; a node with
links to two or more nodes ends its track, and the tracks that start there have it as parent (report["parents"]).
Where chains agree the solution is theirs; where they disagree the side with more votes wins; where
none has a say the tracker's masks and links stay. Composing one chain alone gives back its own labels inside its crop
and frames (harness.eval.fidelity checks that), joined to the rest by the tracker's links. HiGHS (scipy) solves a
whole well (~10^5 nodes and links) in seconds.

Boxes an answer drew around a cell (its outline is wrong there) go with the cell to the track it ends up in
(report["prompts"]), with the frames where the cell is one tracker mask of its own and unboxed (anchors), the frames
where that track's mask is one a chain made (redraw), and the box frames grouped by the chain that drew them
(stretches), for harness.reseg to redraw from.

  labels, report, chains = merge(rows_by_chain, frames)
"""
import time
import numpy as np

from . import config as cfg
from .evidence import evidence


def merge(groups, frames):
    t0 = time.time()
    ev = evidence(groups, frames)
    t1 = time.time()
    keep, links, rep = _solve(ev)
    labels, tid, rep2 = _paint(ev, keep, links, rep.pop("order"))
    rep.update(rep2)
    rep["prompts"] = _prompts(ev, keep, tid)
    rep.update({"candidates": len(ev.node_frame), "made_candidates": int(sum(ev.node_made)), "candidate_links": len(ev.edges),
                "stated_divisions": len(ev.div),
                "evidence_s": round(t1 - t0, 1), "solve_s": round(time.time() - t1, 1),
                "node_disagreements": sum(1 for ops in ev.node_ops if len({o for _, o in ops}) > 1),
                "link_disagreements": sum(1 for e in ev.edges.values() if len({o for _, o in e["ops"]}) > 1)})
    return labels, rep, ev.chains


def _solve(ev):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    pol = cfg.policy()
    eps = pol.get("compose.tracker_weight", 0.1)
    w = lambda i, f: 1.0 + 0.05 * min(ev.chains[i].margin(f), 10) / 10   # more context, slightly more say
    N = len(ev.node_frame)
    elist = list(ev.edges)
    E = len(elist)
    dlist = list(ev.div)                  # nodes said to divide: one more variable each
    dvar = {nd: N + E + k for k, nd in enumerate(dlist)}
    c = np.zeros(N + E + len(dlist))
    for nd, k in dvar.items():
        d = ev.div[nd]
        c[k] = (eps if d["tracker"] else 0.0) + sum(op * w(i, ev.node_frame[nd]) for i, op in d["ops"])
    for nd, ops in enumerate(ev.node_ops):
        f = ev.node_frame[nd]
        c[nd] = (0.0 if ev.node_made[nd] else eps) + sum(op * w(i, f) for i, op in ops)
    for j, (a, b) in enumerate(elist):
        e = ev.edges[(a, b)]
        fm = (ev.node_frame[a] + ev.node_frame[b]) / 2
        c[N + j] = (eps if e["tracker"] else 0.0) + sum(op * w(i, fm) for i, op in e["ops"])
    rows, cols, vals, ub = [], [], [], []
    r = 0
    out_of, into = {}, {}
    for j, (a, b) in enumerate(elist):
        out_of.setdefault(a, []).append(j); into.setdefault(b, []).append(j)
    for side in (out_of, into):           # links out of (into) a node: at most one, and only if the node is kept
        for nd, js in side.items():
            rows += [r] * (len(js) + 1); cols += [N + j for j in js] + [nd]; vals += [1.0] * len(js) + [-1.0]
            if side is out_of and nd in dvar:   # a division: as many links out as daughters were stated
                rows.append(r); cols.append(dvar[nd]); vals.append(1.0 - ev.div[nd]["n"])
            ub.append(0.0); r += 1
    for nd, k in dvar.items():            # only a kept node divides
        rows += [r, r]; cols += [k, nd]; vals += [1.0, -1.0]; ub.append(0.0); r += 1
    for a, b in _overlaps(ev):            # overlapping candidates: not both
        rows += [r, r]; cols += [a, b]; vals += [1.0, 1.0]; ub.append(1.0); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, len(c))).tocsr()
    t = time.time()
    res = milp(-c, constraints=LinearConstraint(A, -np.inf, np.array(ub)), integrality=np.ones(len(c)), bounds=Bounds(0, 1),
               options={"time_limit": pol.get("compose.ilp_time_limit", 600), "mip_rel_gap": 0})
    if res.x is None:
        raise RuntimeError(f"ILP: {res.message}")
    x = res.x > 0.5
    keep = {nd for nd in range(N) if x[nd]}
    links = [elist[j] for j in range(E) if x[N + j]]
    return keep, links, {"order": {nd: c[nd] for nd in keep}, "objective": round(float(-res.fun), 2),
                         "ilp_status": res.message, "ilp_s": round(time.time() - t, 1)}


def _overlaps(ev, frac=0.1):
    """Pairs of candidates in one frame that share at least frac of the smaller one's pixels (tracker masks never
    overlap each other, so every pair has a made one)."""
    H, W = ev.shape
    by_frame = {}
    for nd, f in enumerate(ev.node_frame):
        by_frame.setdefault(f, []).append(nd)
    out = []
    for f, nds in by_frame.items():
        made = [nd for nd in nds if ev.node_made[nd]]
        if not made:
            continue
        tr = {ev.node_tid[nd]: nd for nd in nds if not ev.node_made[nd]}
        img = np.zeros(H * W, np.int64)
        for k, nd in tr.items():
            img[ev.node_pix[nd]] = k
        for m in made:
            p = ev.node_pix[m]
            u, cnt = np.unique(img[p], return_counts=True)
            for k, n in zip(u.tolist(), cnt.tolist()):
                if k and n >= frac * min(len(p), len(ev.node_pix[tr[k]])):
                    out.append((m, tr[k]))
        for x, m in enumerate(made):
            for m2 in made[x + 1:]:
                n = len(np.intersect1d(ev.node_pix[m], ev.node_pix[m2], assume_unique=True))
                if n and n >= frac * min(len(ev.node_pix[m]), len(ev.node_pix[m2])):
                    out.append((m, m2))
    return out


def _paint(ev, keep, links, order):
    """Label images: kept nodes painted lowest score first (the node with more say wins a shared pixel), each node
    named by the track its links put it in. A track ends at a node with two or more links out (a division); the
    tracks that start at the other ends have it as parent."""
    H, W = ev.shape
    nxt, prv = {}, {}
    for a, b in links:
        nxt.setdefault(a, []).append(b); prv[b] = a
    tid, parents, n = {}, {}, 0
    for nd in sorted(keep, key=lambda nd: ev.node_frame[nd]):
        p = prv.get(nd)
        if p is not None and len(nxt[p]) == 1:
            continue
        n += 1
        if p is not None:                # a mother's track starts in an earlier frame: it is numbered already
            parents[n] = tid[p]
        x = nd
        while x is not None:
            tid[x] = n
            x = nxt[x][0] if len(nxt.get(x, ())) == 1 else None
    labels = {f: np.zeros(H * W, np.int32) for f in ev.frames}
    by_frame = {}
    for nd in keep:
        by_frame.setdefault(ev.node_frame[nd], []).append(nd)
    lost = 0
    for f, nds in by_frame.items():
        img = labels[f]
        for nd in sorted(nds, key=lambda nd: order.get(nd, 0.0)):
            img[ev.node_pix[nd]] = tid[nd]
        present = set(np.unique(img).tolist())
        lost += sum(1 for nd in nds if tid[nd] not in present)
    labels = {f: img.reshape(H, W) for f, img in labels.items()}
    return labels, tid, {"kept": len(keep), "made_kept": sum(1 for nd in keep if ev.node_made[nd]), "links": len(links),
                         "tracks": n, "painted_over": lost, "parents": parents,
                         "divisions": sum(1 for v in nxt.values() if len(v) > 1)}


def _prompts(ev, keep, tid):
    """{track: {"boxes": {frame: box}, "anchors": [frame], "redraw": [frame], "stretches": [[frame]]}} for
    harness.reseg. A box goes to the track of the cell's node in its frame, or in the nearest frame the cell has a
    kept node in; a frame boxed twice keeps the box of the chain that saw more around it."""
    fs = set(ev.frames)
    where = {}                                   # (chain, label) -> {frame: kept node}
    for (i, nd), (v, _) in ev.lid.items():
        if nd in keep:
            where.setdefault((i, v), {})[ev.node_frame[nd]] = nd
    boxes, prio, src = {}, {}, {}
    for i, c in enumerate(ev.chains):
        for v, bx in c.boxes.items():
            have = where.get((i, v))
            if not have:
                continue
            for f, b in bx.items():
                if f not in fs:
                    continue
                t = tid[have[min(have, key=lambda g: abs(g - f))]]
                p = c.margin(f)
                if p > prio.get((t, f), -1.0):
                    boxes.setdefault(t, {})[f] = tuple(float(x) for x in b)
                    prio[(t, f)], src[(t, f)] = p, i
    anchors = {}
    for i, c in enumerate(ev.chains):
        for v, fr in c.anchors.items():
            for f in fr:
                nd = where.get((i, v), {}).get(f)
                if nd is not None:
                    anchors.setdefault(tid[nd], set()).add(f)
    made_in = {}
    for nd in keep:
        if ev.node_made[nd]:
            made_in.setdefault(tid[nd], set()).add(ev.node_frame[nd])
    stretches = {}                               # a track boxed by several chains: one stretch per chain
    for (t, f), i in src.items():
        stretches.setdefault(t, {}).setdefault(i, []).append(f)
    return {t: {"boxes": bx, "anchors": sorted(anchors.get(t, set()) - set(bx)), "redraw": sorted(made_in.get(t, ())),
                "stretches": sorted(sorted(fr) for fr in stretches[t].values())}
            for t, bx in boxes.items()}
