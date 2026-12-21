"""Per-frame centroid + identity errors against the reference (L3): the count of the first round, still the reward of
ReST and of the human-trajectory page (harness.rl.reward), the fidelity check and the review page."""
import numpy as np
from scipy import ndimage

from ..data import stats
from .reference import ref_pairs


MATCH_PX, EDGE_PX = 8, 10


def track_errors(frames, crop, labels=None):
    """Centroid + identity errors against the reference (what matters for migration tracking): per frame,
    cells are paired by centroid (Hungarian, <= MATCH_PX); unpaired reference cells are missed, unpaired
    cells of ours are extra, and a reference track paired with a different id of ours than in its previous
    paired frame is an id switch. Cells within EDGE_PX of the crop edge are cut off and not counted.
    Pairs further apart than MATCH_PX are barred before the assignment: an ungated assignment trades a correct
    1 px pair for a cheaper total that includes a cell nobody segmented, and counts a missed + extra on a cell
    the tracker got right (about half the errors of 01_A1c/01_A2c until 2026-11-03).
    -> [(frame, y, x, kind)]"""
    return errors_between(ref_pairs(frames, crop, labels), crop)


def errors_between(triples, crop):
    """track_errors for any two labellings: triples yields (frame, ours, reference) crop images."""
    from scipy.optimize import linear_sum_assignment
    h, w = crop[2] - crop[0], crop[3] - crop[1]
    inner = lambda c: EDGE_PX <= c[0] <= h - EDGE_PX and EDGE_PX <= c[1] <= w - EDGE_PX
    errs, last = [], {}
    for f, a, b in triples:
        sa, sb = stats(a), stats(b)
        A, B = list(sa), list(sb)
        pairs = []
        if A and B:
            ca, cb = np.array([sa[i][0] for i in A]), np.array([sb[j][0] for j in B])
            d = np.hypot(ca[:, None, 0] - cb[None, :, 0], ca[:, None, 1] - cb[None, :, 1])
            r, c = linear_sum_assignment(np.where(d <= MATCH_PX, d, 1e6))
            pairs = [(A[i], B[j]) for i, j in zip(r, c) if d[i, j] <= MATCH_PX]
        pa, pb = {x for x, _ in pairs}, {y for _, y in pairs}
        errs += [(f, *sb[j][0], "missed") for j in B if j not in pb and inner(sb[j][0])]
        errs += [(f, *sa[i][0], "extra") for i in A if i not in pa and inner(sa[i][0])]
        for i, j in pairs:
            if j in last and last[j] != i and inner(sb[j][0]):
                errs.append((f, *sb[j][0], "id switch"))
            last[j] = i
    return [(int(f), float(y), float(x), k) for f, y, x, k in errs]


def on_edited(errs, labels, raw, px=12):
    """Errors that sit on a cell the answer changed (its mask is not exactly one tracker mask under its own id)
    in that frame; differences elsewhere in the window are things the model did not touch."""
    out = []
    for e in errs:
        f, y, x, _ = e
        lab, base = labels[f], raw(f)
        for v in np.unique(lab):
            if not v:
                continue
            m = lab == v
            under = np.unique(base[m])
            if list(under) == [v] and (base == v).sum() == m.sum():
                continue  # untouched
            cy, cx = ndimage.center_of_mass(m)
            if np.hypot(cy - y, cx - x) <= px:
                out.append(e)
                break
    return out


def same(s, others, px=8):
    return any(o[0] == s[0] and o[3] == s[3] and np.hypot(o[1] - s[1], o[2] - s[2]) <= px for o in others)
