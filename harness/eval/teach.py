"""Answers from the reference (L3): what a perfect answer to an event window is, read off the hand-corrected
reference. Training targets for a local model, and the upper bound of what the answer grammar can express.

For every reference cell in the window region, one token per frame is derived from how the tracker's masks
overlap it: a mask lying mostly on the cell is the cell's own mask (several: fragments, A+B; one that covers
less than half of the cell: partial, A*); a neighbour's mask that covers the cell is a merged mask (the
neighbour's letter, shared); no mask at all is "?"; fewer than MIN_PX pixels in the crop is "-". An own mask whose
centroid is off the cell's by more than OFF_PX, or a mere scrap of the cell, is partial too (redrawn). Cells whose
tokens follow one letter throughout are left out, unless they share a letter with a listed cell in some
frame (a merged mask must be claimed by both). Tracker masks that lie mostly on no reference cell, or that no cell
claims (a scrap beside a cell with a mask of its own, a mask on debris), are spurious, unless most of the mask lies
outside the crop (harness.data.cut_by_crop: the window cannot tell).
Cells with a missed, partial, fragmented or shared mask get the reference's box in those frames.
Divisions (the reference's man_track.txt): a reference cell whose mother is in the region before it gets "mother", the
mother's row. A mother and her daughters are listed unless the tracker has the same lineage on clean letters (each
daughter one letter of a track whose tracker parent is the mother's one letter; for a mother with one child, one cell
under two reference ids, also when the two share a letter), and whenever one of them is listed for another reason: a
listed row is the cell's whole story. With the policy's answer.divisions: stated, a mother with two or more daughters
is listed with them in every case, so the answer confirms a division the tracker has right instead of leaving it out. A cell on one letter of a track that the tracker made a daughter, and that is no
daughter of that mother in the reference (a neighbour, a cell that came into view), is listed as well: its row
without "mother" says so.

  answer = teach(e, letter, seg=None, parents=None)
                                         e: an event (frames, crop, t), letter: {str(label): letter} of prompt.build;
                                         seg: labels per frame for a continuation window (its corrected labels);
                                         parents: {label: mother's label} of those labels (default: the tracker's)
  rows   = oracle_rows(events, nv=0)     results.jsonl rows with these answers, scored like a model's
"""
import json
import numpy as np, tifffile

from .. import config as cfg
from ..data import seg_of, overlaps, stats, cut_by_crop, track_parents
from .taxonomy import parents as lineage_of

MIN_PX = 20        # a cell with fewer pixels in the crop is not in the region
OWN = 0.5          # a mask with this share of its pixels on a cell belongs to the cell
COVER = 0.3        # a neighbour's mask covering this share of a cell is a merged mask
PARTIAL = 0.5      # an own mask covering less than this share of the cell is partial
SPURIOUS = 0.3     # a mask with less than this share of its pixels on any cell is not a cell
OFF_PX = 8         # an own mask whose centroid is further than this from the cell's is redrawn (score.MATCH_PX)


def ref_of(crop):
    y0, x0, y1, x1 = crop
    card = cfg.card()
    cache = {}
    def fn(t):
        if t not in cache:
            cache[t] = tifffile.imread(card.gt(card.reference) / "SEG" / f"man_seg{t:03d}.tif")[y0:y1, x0:x1]
        return cache[t]
    return fn


def describe(toks, lo, kin=None):
    """A short note from the tokens: what went wrong with this cell (kin: what it is to another listed cell)."""
    notes, run = [kin] if kin else [], {}
    for k, tk in enumerate(toks):
        off = f"t{lo + k:+d}"
        if tk == "?":
            run.setdefault("no mask", []).append(off)
        elif tk.endswith("*"):
            run.setdefault(f"mask {tk[:-1]} covers only part of it", []).append(off)
        elif "+" in tk:
            run.setdefault(f"in pieces {tk}", []).append(off)
    for what, offs in run.items():
        notes.append(f"{what} at {offs[0]}" + (f"..{offs[-1]}" if len(offs) > 1 else ""))
    letters = [t.replace("*", "") for t in toks if t not in ("?", "-") and "+" not in t]
    seq = [l for i, l in enumerate(letters) if i == 0 or l != letters[i - 1]]
    if len(seq) > 1:
        notes.append("its letter changes " + " -> ".join(seq))
    return "; ".join(notes) or "shares a mask with a neighbour"


def teach(e, letter, seg=None, parents=None):
    """seg(frame) -> crop labels to read the tracker's masks from: a continuation window's corrected labels
    (the letters of its prompt name those); default the tracker's own masks. parents: the lineage of those labels."""
    frames = list(range(e["frames"][0], e["frames"][1] + 1))
    t, crop = e["t"], e["crop"]
    card = cfg.card()
    ref_par = lineage_of(card.gt(card.reference) / "TRA" / "man_track.txt")
    if parents is None:
        parents = track_parents()
    label_of = {v: int(k) for k, v in letter.items()}
    seg, ref = (seg if seg is not None else seg_of(crop)), ref_of(crop)
    side = crop[2] - crop[0]
    per_cell, shared_at, spur = {}, {}, {}
    boxes = {}

    def box(c, f):
        ys, xs = np.nonzero(ref(f) == c)
        if len(ys):
            boxes.setdefault(c, {})[f"{f - t:+d}"] = [round(float(v), 4) for v in (xs.min() / side, ys.min() / side, (xs.max() + 1) / side, (ys.max() + 1) / side)]

    for k, f in enumerate(frames):
        a, b = seg(f), ref(f)
        sa, sb, ov = stats(a), stats(b), overlaps(a, b)
        by_cell, on_cell = {}, {}
        for (m, c), n in ov.items():
            if str(m) in letter:
                by_cell.setdefault(c, []).append((m, n))
                on_cell[m] = on_cell.get(m, 0) + n
        # a mask lying mostly on no cell is not a cell; the cells under it see no mask
        bad = {m for m, (cen, area) in sa.items() if on_cell.get(m, 0) < SPURIOUS * area}
        used = set()
        for c, (cen, area) in sb.items():
            toks = per_cell.setdefault(c, ["-"] * len(frames))
            cand = [(m, n) for m, n in by_cell.get(c, []) if m not in bad]
            if area < MIN_PX:  # cut off by the crop: a mask on it is still its mask
                used |= {m for m, n in cand if n >= 0.5 * area}
                continue
            masks = [(m, n) for m, n in cand if n >= MIN_PX or n >= 0.5 * area]
            belong = [(m, n) for m, n in masks if n >= OWN * sa[m][1]]
            if not masks:  # only a scrap of its own: a partial mask to redraw, not a missed cell beside a spurious mask
                belong = masks = [(m, n) for m, n in cand if n >= OWN * sa[m][1]]
            if not masks:
                toks[k] = "?"
            elif belong:
                used |= {m for m, _ in belong}
                ls = [letter[str(m)] for m, _ in sorted(belong, key=lambda x: -x[1])]
                cov = sum(n for _, n in belong) / area
                off = len(belong) == 1 and float(np.hypot(*(sa[belong[0][0]][0] - cen))) > OFF_PX
                toks[k] = "+".join(ls) + ("*" if len(ls) == 1 and (cov < PARTIAL or off) else "")
            else:
                shared = [(m, n) for m, n in masks if n >= COVER * area]
                if not shared:
                    toks[k] = "?"
                else:
                    m = max(shared, key=lambda x: x[1])[0]
                    used.add(m)
                    toks[k] = letter[str(m)]
                    shared_at.setdefault((k, letter[str(m)]), set()).add(c)
            if toks[k] == "?" or "+" in toks[k] or "*" in toks[k] or (k, toks[k]) in shared_at:
                box(c, f)
        # masks no cell claims (scraps beside a cell that has a mask of its own, masks on debris or background) are not cells
        for m in sa:
            if str(m) in letter and m not in used and not cut_by_crop(f, m, sa[m][1]):  # mostly outside: not judged here
                spur.setdefault(letter[str(m)], []).append(f - t)
    # a merged mask: every cell under it must claim it, and the owner needs a box too (only boxes tell them apart)
    for (k, l), cs in shared_at.items():
        for c, toks in per_cell.items():
            if toks[k].replace("*", "") == l and c not in cs:
                box(c, frames[k])
    # which cells to list: not one clean letter throughout, or sharing a letter with a listed cell
    def clean(toks):
        ls = {x for x in toks if x != "-"}
        return len(ls) == 1 and all(x not in ("?",) and "+" not in x and "*" not in x for x in ls)
    listed = {c for c, toks in per_cell.items() if any(x != "-" for x in toks) and not clean(toks)}
    # lineage: a cell's mother, when she is in the region before it; the family is listed where the tracker's lineage differs
    span = {c: [k for k, x in enumerate(toks) if x != "-"] for c, toks in per_cell.items()}
    mother = {c: p for c, p in ref_par.items() if span.get(c) and span.get(p) and span[p][-1] < span[c][0]}
    kids = {}
    for c, p in mother.items():
        kids.setdefault(p, []).append(c)
    one = lambda c: next(iter({x for x in per_cell[c] if x != "-"})) if clean(per_cell[c]) else None   # its one clean letter
    # answer.divisions: stated lists every division (a mother with two or more daughters in the region), also one the
    # tracker has right: the answer then confirms it, where leaving it out says nothing (default: changed)
    stated = cfg.policy().get("answer.divisions", "changed") == "stated"
    for p, cs in kids.items():
        for c in cs:
            lc, lp = one(c), one(p)
            same = lc is not None and lp is not None and (parents.get(label_of[lc]) == label_of[lp] or len(cs) == 1 and lc == lp)
            if not same or stated and len(cs) > 1:
                listed |= {c, p}
    for c in per_cell:                   # the tracker's daughter, in the reference no daughter of that mother
        lc = one(c)
        q = parents.get(label_of[lc]) if lc is not None else None
        if q is not None and str(q) in letter and not (c in mother and one(mother[c]) == letter[str(q)]):
            listed.add(c)
    grew = True
    while grew:
        grew = False
        for c, toks in per_cell.items():
            if c in listed:
                continue
            for d in list(listed):
                if any(x != "-" and x.replace("*", "") == y.replace("*", "") and "+" not in x and "+" not in y
                       for x, y in zip(toks, per_cell[d])):
                    listed.add(c); grew = True; break
        for c in list(listed):           # a listed cell's mother and daughters are listed with it
            for d in [mother.get(c), *kids.get(c, [])]:
                if d is not None and d not in listed:
                    listed.add(d); grew = True
    cells, row = [], {c: n for n, c in enumerate(sorted(listed), 1)}
    lo = frames[0] - t
    for c in sorted(listed):
        toks = per_cell[c]
        kin = f"born in a division at t{lo + span[c][0]:+d}" if c in mother and len(kids[mother[c]]) > 1 else \
              f"divides after t{lo + span[c][-1]:+d}" if len(kids.get(c, [])) > 1 else None
        cell = {"masks": " ".join(toks), "confidence": 0.9, "note": describe(toks, lo, kin)}
        if c in mother:
            cell["mother"] = row[mother[c]]
        if boxes.get(c):
            cell["boxes"] = dict(sorted(boxes[c].items(), key=lambda kv: int(kv[0])))
        cells.append(cell)
    spurious = [{"mask": l, "frames": sorted(set(fs)), "confidence": 0.9} for l, fs in sorted(spur.items())]
    reason = ("Read off the corrected tracking: positions and motion of each cell are continuous across the frames."
              if cells or spurious else "Every cell keeps one mask and one letter through the window.")
    return {"cells": cells, "spurious": spurious, "reason": reason}


def oracle_rows(events, nv=0, budget=8192):
    """results.jsonl-style rows whose answers are the reference's, for scoring with harness.eval.score: the events'
    first windows, and the planned windows of the events too long to ask at once (harness.chain.planned), each answered
    on the labels the answers before it left. No continuation windows for cells left open."""
    from ..prompt import build, motion
    from ..answer import apply, corrected, scoped, track_scoped
    from ..chain import planned, told
    from ..data import FnSeg
    mot, rows, pol = motion(), [], cfg.policy()
    scope = pol.get("answer.scope", "window")

    def ask(ev, fn=None, settled=None, side=None, lin=None):
        built, info = build(ev, mot, fn, settled, side, nv, budget, lin)
        focus = [info["letter"][str(l)] for l in ev["focus"] if str(l) in info["letter"]]
        ans = teach(ev, info["letter"], FnSeg(fn) if fn else None, lin)
        if scope == "track":  # a track-level answer lists only the flagged tracks and the cells sharing a mask with them
            ans = track_scoped(ans, focus)
        return {"event": ev["root"], "part": ev["id"], "side": side, "t": ev["t"], "crop": ev["crop"], "group": ev.get("group"),
                "focus_letters": focus, "scope": scope, **({"planned": True} if ev.get("planned") else {}),
                "settled": list(settled) if settled else None, "text": json.dumps(ans), "answer": ans, "tool_log": [],
                "usage": {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}, "cost": 0.0,
                "prompt": built.text, "needs_review": [], **info}

    for e in events:
        rows.append(ask(dict(e, root=e["id"])))
        if e.get("plan"):
            r0, raw = rows[-1], seg_of(e["crop"])
            out, _, ext = apply(scoped(r0), r0, raw, e["t"])
            lin = told(track_parents() if cfg.card().human.get("divides") else {}, ext)
            rows += planned(e, raw, corrected(raw, out, ext, r0["frames"]), lin, (r0, ext, out), ask, pol.frames("chain.overlap"))[0]
    return rows
