"""Boxes from the reference (L3): what harness.reseg makes of perfect boxes, drawn where an answer would draw them.

Every cell of an answer that the tokens cannot draw by themselves (a missed, partial, shared or fragmented mask in
some frame) gets the reference box of its cell in those frames, and with context=True in the look-only frames too.
The cell's reference cell is the one its masks overlap most over the window; a reference cell is boxed for one
cell of an answer only, the one that overlaps it most. A cell written n times (n cells that
share every mask, which only boxes can tell apart) gets, in every frame, the boxes of the n reference cells its
masks overlap most.
"""
import numpy as np, tifffile

from ..answer import apply, parse
from ..data import seg_of
from ..prompt import context_frames
from .. import config as cfg


def with_boxes(row, context=False):
    ans = row.get("answer") or {}
    frames, crop = row["frames"], row["crop"]
    track_of = {v: int(k) for k, v in row["letter"].items()}
    card = cfg.card()
    y0, x0, y1, x1 = crop
    side = crop[2] - crop[0]
    ref = lambda f: tifffile.imread(card.gt(card.reference) / "SEG" / f"man_seg{f:03d}.tif")[y0:y1, x0:x1]
    def box_of(cell, fs):
        out = {}
        for f in fs:
            ys, xs = np.nonzero(ref(f) == cell)
            if len(ys):
                out[f"{f - row['t']:+d}"] = [round(float(v), 4) for v in (xs.min() / side, ys.min() / side, (xs.max() + 1) / side, (ys.max() + 1) / side)]
        return out
    new = [dict(c) for c in ans.get("cells") or []]
    groups = {}
    for i, c in enumerate(new):
        groups.setdefault(" ".join(str(c.get("masks", "")).replace("*", "").split()), []).append(i)
    for key, idx in groups.items():
        toks = key.split()
        if len(idx) < 2 or len(toks) != len(frames):
            continue
        votes = {}
        for f, tk in zip(frames, toks):
            r = ref(f)[np.isin(seg_of(crop)(f), [track_of[l] for l in tk.split("+") if l in track_of])]
            for v, n in zip(*np.unique(r[r > 0], return_counts=True)):
                votes[int(v)] = votes.get(int(v), 0) + int(n)
        for i, cell in zip(idx, sorted(votes, key=votes.get, reverse=True)):
            new[i]["boxes"] = box_of(cell, frames + (context_frames(frames) if context else []))
    ans = dict(ans, cells=new)
    out, _, ext = apply(ans, row, seg_of(crop), row["t"])
    cells = [c for c in parse(ans, set(track_of)) if len(c["tokens"]) == len(frames)]
    # the answer's cells in parse order: the first of each key, of the right length
    seen, kept = set(), []
    for i, c in enumerate(ans.get("cells") or []):
        key = (" ".join(str(c.get("masks", "")).replace("*", "").split()), repr(c.get("boxes") or {}))
        if key not in seen:
            seen.add(key)
            if len(str(c.get("masks", "")).split()) == len(frames):
                kept.append(i)
    claims = [{} for _ in frames]
    for c in cells:
        for k, tk in enumerate(c["tokens"]):
            if isinstance(tk, tuple):
                for l in tk[0]:
                    claims[k][l] = claims[k].get(l, 0) + 1
    chosen = {}                          # reference cell -> (overlap, answer cell index, frames to box)
    for i, cid, c in zip(kept, ext["ids"], cells):
        odd = [f for k, (f, tk) in enumerate(zip(frames, c["tokens"]))
               if tk == "?" or isinstance(tk, tuple) and (tk[1] or len(tk[0]) > 1 or any(claims[k][l] > 1 for l in tk[0]))]
        if not odd or new[i].get("boxes"):
            continue
        votes = {}
        for f in frames:
            r = ref(f)[out[f][0] == cid]
            for v, n in zip(*np.unique(r[r > 0], return_counts=True)):
                votes[int(v)] = votes.get(int(v), 0) + int(n)
        if not votes:
            continue
        cell = max(votes, key=votes.get)
        if votes[cell] > chosen.get(cell, (0,))[0]:
            chosen[cell] = (votes[cell], i, odd)
    taken = {i for i, c in enumerate(new) if c.get("boxes")}
    for cell, (_, i, odd) in chosen.items():
        if i not in taken:
            new[i]["boxes"] = box_of(cell, odd + (context_frames(frames) if context else []))
    return dict(row, answer=dict(ans, cells=new))
