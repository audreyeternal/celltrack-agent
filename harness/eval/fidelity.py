"""Does a composition keep what each chain said? (L3) Inside every chain's crop and frames the composed tracking is
compared with the chain's own labels (harness.evidence.Chain.labels, the ones the event path scores), with the
centroid + identity count of harness.eval.score taking the chain's labels as the reference. Zero for a chain means
the composition gave back exactly its answer there; where chains overlap and disagree, one of them must lose.

"asserted" counts the same only on the cells a chain asserts (Chain.asserted: cells its answers listed or changed):
a cell the chain left to the tracker is no say, and another chain may change it (track-scoped answers, where a
chain speaks only for its flagged tracks, differ from the composition in the rest of their crop without conflict).

  rep = fidelity(labels, chains)      -> {"total": n, "kinds": {...}, "chains": {event: n}, "asserted": {...}}
"""
import numpy as np
from .score import errors_between

KINDS = ("missed", "extra", "id switch")


def fidelity(labels, chains):
    per, kinds = {}, dict.fromkeys(KINDS, 0)
    for c in chains:
        y0, x0, y1, x1 = c.crop
        fr = [f for f in c.frames if f in labels]
        errs = errors_between(((f, labels[f][y0:y1, x0:x1], c.labels[f]) for f in fr), c.crop)
        per[c.event] = len(errs)
        for e in errs:
            kinds[e[3]] += 1
    a_per, a_kinds = {}, dict.fromkeys(KINDS, 0)
    for c in chains:
        y0, x0, y1, x1 = c.crop
        fr = [f for f in c.frames if f in labels and c.asserted.get(f)]
        def pairs():
            for f in fr:
                mine = np.isin(c.labels[f], list(c.asserted[f]))
                comp = labels[f][y0:y1, x0:x1]
                yield f, np.where(mine, comp, 0), np.where(mine, c.labels[f], 0)
        errs = errors_between(pairs(), c.crop)
        a_per[c.event] = len(errs)
        for e in errs:
            a_kinds[e[3]] += 1
    return {"total": sum(per.values()), "kinds": kinds, "chains_differing": sum(1 for v in per.values() if v), "chains": per,
            "asserted": {"total": sum(a_per.values()), "kinds": a_kinds, "chains_differing": sum(1 for v in a_per.values() if v)}}
