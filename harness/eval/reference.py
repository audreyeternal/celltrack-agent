"""Differences between a labelling and the hand-corrected reference (L3)."""
import numpy as np, tifffile

from ..data import stats, overlaps
from .. import config as cfg



def ref_pairs(frames, crop, labels=None):
    y0, x0, y1, x1 = crop
    card = cfg.card()
    for f in frames:
        b = tifffile.imread(card.gt(card.reference) / "SEG" / f"man_seg{f:03d}.tif")[y0:y1, x0:x1]
        a = labels[f] if labels is not None else tifffile.imread(card.gt() / "SEG" / f"man_seg{f:03d}.tif")[y0:y1, x0:x1]
        yield f, a, b


def sites_between(pairs):
    """Differences between a labelling a and a reference b over consecutive frames, given (frame, a, b)."""
    sites = []
    prev = None
    for f, a, b in pairs:
        sa, sb, ov = stats(a), stats(b), overlaps(a, b)
        by_a, by_b = {}, {}
        for (x, y), c in ov.items():
            by_a.setdefault(x, []).append((c, y)); by_b.setdefault(y, []).append((c, x))
        for x, (c, ar) in sa.items():
            big = [y for n, y in by_a.get(x, []) if n >= 20 and n >= 0.2 * sb[y][1]]
            if not by_a.get(x):
                sites.append((f, *c, "removed"))
            elif len(big) >= 2:
                sites.append((f, *c, "merged mask split"))
        match_b = {}
        for y, (c, br) in sb.items():
            lst = sorted(by_b.get(y, []), reverse=True)
            big = [x for n, x in lst if n >= 20 and n >= 0.2 * sa[x][1]]
            if not lst or lst[0][0] < 0.2 * br:
                sites.append((f, *c, "added cell"))
            elif len(big) >= 2:
                sites.append((f, *c, "fragments merged"))
            elif lst[0][0] < 0.6 * br and sa[lst[0][1]][1] < 0.6 * br:
                sites.append((f, *c, "partial mask"))
            if lst and lst[0][0] >= 0.2 * br:
                match_b[y] = lst[0][1]
        if prev is not None:  # identity: the original id under a reference track changes between frames
            pm, psb = prev
            for y, x in match_b.items():
                if y in pm and pm[y] != x:
                    sites.append((f - 1, *psb[y][0], "identity change"))
        prev = (match_b, sb)
    return sites


def covered(sites, wins):
    f = np.array([s[0] for s in sites]); y = np.array([s[1] for s in sites]); x = np.array([s[2] for s in sites])
    last = f + np.array([s[3] == "identity change" for s in sites])
    hit = np.zeros(len(sites), bool)
    for f0, f1, y0, x0, y1, x1 in wins:
        hit |= (f0 <= f) & (last <= f1) & (y0 <= y) & (y <= y1) & (x0 <= x) & (x <= x1)
    return hit
