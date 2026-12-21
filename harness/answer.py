"""Apply an event-level answer (hardcase_compare.py variant B) to the tracker's masks.

The answer lists real cells, each as one token per window frame: "A" (track A's mask), "A*" (A covers
only part of the cell), "A+B" (two masks of one cell), "?" (visible, no mask), "-" (not in the region).
A letter claimed by two cells in one frame is a merged mask and is divided by nearest seed between the
cells' positions interpolated from the frames where each has a mask of its own or a box; a "?" cell gets a
small disk at its interpolated position, and a mask marked partial is moved there too (its centre is off).
A cell may carry boxes ({offset: [x0, y0, x1, y1]} as fractions of the panel side, in window or look-only
frames): their centres are positions of the cell, and the boxes themselves go on to harness.reseg, which
redraws the cell from them.
Each listed cell is named after the track of the first frame where it
has a mask to itself. A cell that is a daughter of another listed cell says so with "mother": the row of the mother in
the list, counted from 1. The mother's row ends ("-") where the daughters' rows begin; a mother with two or more
daughters divides, with one she is the same cell going on under another row. A row is the cell's whole story in the
window: a listed cell without "mother" is no daughter, a listed cell that no row names as mother does not divide,
whatever the tracker linked. Masks listed under "spurious" (not a cell) are removed in the given frames (one of a cell's size only above
the policy's apply.spurious_cell_confidence). After
the window, the track a cell occupies in the last window frame continues under the cell's id.

  labels = apply(answer, info, seg, t) -> {frame: (label image (crop), kinds)}, {label: description},
                                          {"ids": the cells' labels, "parents": {daughter label: mother label}, ...}
"""
import hashlib, re
import numpy as np
from scipy import ndimage

from . import config as cfg



def row_no(v):
    """A "mother" value -> the row it names (counted from 1), None when it names none."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int) or isinstance(v, str) and v.strip().isdigit():
        return int(v)
    return None


def parse(answer, letters):
    """-> list of {tokens: [(letters, partial) | '?' | None], conf, note, boxes, mother}; mother is the parsed cell
    that the row names as this cell's mother, None without one."""
    out, seen, at = [], {}, {}
    for n, c in enumerate((answer or {}).get("cells") or [], 1):
        key = (" ".join(str(c.get("masks", "")).replace("*", "").split()), repr(c.get("boxes") or {}))
        if key in seen:  # the same cell written twice is one cell; two cells sharing every mask are told apart by their boxes
            at[n] = seen[key]
            continue
        seen[key] = at[n] = len(out)
        toks = []
        for tok in str(c.get("masks", "")).split():
            if tok == "-":
                toks.append(None)
            elif tok == "?":
                toks.append("?")
            else:
                partial = "*" in tok
                ls = [x for x in re.split(r"\+", tok.replace("*", "")) if x in letters]
                toks.append((ls, partial) if ls else None)
        out.append({"tokens": toks, "conf": c.get("confidence"), "note": c.get("note"), "boxes": c.get("boxes") or {},
                    "mother": row_no(c.get("mother"))})
    for c in out:
        c["mother"] = out[at[c["mother"]]] if c["mother"] in at else None
    return out


def lineage(cells):
    """-> for every parsed cell the index of its mother in cells, or None. A "mother" statement holds when the mother
    is in the list and her last frame in the region is before the daughter's first (a mother does not live on beside
    her daughter); any other is dropped, as a malformed box is."""
    span = []
    for c in cells:
        ks = [k for k, tk in enumerate(c["tokens"]) if tk is not None]
        span.append((ks[0], ks[-1]) if ks else None)
    out = []
    for i, c in enumerate(cells):
        j = next((j for j, m in enumerate(cells) if m is c.get("mother")), None)
        out.append(j if j is not None and j != i and span[i] and span[j] and span[j][1] < span[i][0] else None)
    return out


def boxes(cell, t, crop):
    """A parsed cell's boxes -> {frame: (y0, x0, y1, x1)} in crop pixels; offsets are from t, malformed boxes are dropped."""
    side, out = crop[2] - crop[0], {}
    for o, b in (cell.get("boxes") or {}).items() if isinstance(cell.get("boxes"), dict) else ():
        m = re.fullmatch(r"\s*t?\s*([+-]?\s*\d+)\s*", str(o))
        if not m or not isinstance(b, (list, tuple)) or len(b) != 4 or not all(isinstance(v, (int, float)) for v in b):
            continue
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) * side for v in b)
        if x1 > x0 and y1 > y0:
            out[t + int(m.group(1).replace(" ", ""))] = (y0, x0, y1, x1)
    return out


def spurious(answer, letters, t, frames):
    """-> {frame: {letter: confidence}} of masks the answer says are not cells; frames are offsets from t."""
    out = {}
    for s in (answer or {}).get("spurious") or []:
        l = str(s.get("mask", "")).strip()
        if l not in letters:
            continue
        offs = s.get("frames")
        offs = offs if isinstance(offs, list) else [offs]
        for o in offs:
            m = re.fullmatch(r"\s*t?\s*([+-]?\s*\d+)\s*", str(o))
            if m and t + int(m.group(1).replace(" ", "")) in frames:
                f = t + int(m.group(1).replace(" ", ""))
                c = s.get("confidence")
                c = float(c) if isinstance(c, (int, float)) else 1.0
                out.setdefault(f, {})[l] = max(c, out.get(f, {}).get(l, 0.0))
    return out


def apply(answer, info, seg, t):
    """seg(frame) -> crop label image of the tracker. Returns ({frame: relabelled image}, meta per new label)."""
    frames = info["frames"]
    track_of = {v: int(k) for k, v in info["letter"].items()}
    cells = [c for c in parse(answer, set(track_of)) if len(c["tokens"]) == len(frames)]
    # positions where a cell has a mask to itself (not shared, not partial)
    claims = []
    for k in range(len(frames)):
        cnt = {}
        for c in cells:
            tk = c["tokens"][k]
            if isinstance(tk, tuple):
                for l in tk[0]:
                    cnt[l] = cnt.get(l, 0) + 1
        claims.append(cnt)
    # identity: the track of the first frame where the cell has one mask to itself (a cell hidden in a
    # neighbour's merged mask is named after the track it gets once it is segmented on its own); only when
    # two cells would get the same track does the second one get a new id. A daughter is a new cell and always gets
    # a new id: the track she is drawn with may be her mother's before the division (the tracker ran the mother's
    # track on into her), also in the frames before the window, where the track keeps its id
    mother = lineage(cells)
    depth = lambda i: 0 if mother[i] is None else 1 + depth(mother[i])
    ids, used = [None] * len(cells), set()
    for i in sorted(range(len(cells)), key=depth):
        c = cells[i]
        mine = [tk[0][0] for k, tk in enumerate(c["tokens"]) if isinstance(tk, tuple) and len(tk[0]) == 1 and claims[k][tk[0][0]] == 1]
        first = mine[0] if mine else next((tk[0][0] for tk in c["tokens"] if isinstance(tk, tuple)), None)
        cid = track_of[first] if first else None
        if cid in used or cid is None or mother[i] is not None:
            cid = f"{cid}′" if cid is not None else "new"
        while cid in used:
            cid += "′"
        used.add(cid)
        ids[i] = cid
    own, boxed = [], []
    for i, c in enumerate(cells):
        bx = boxes(c, t, info["crop"]) if c.get("boxes") else {}  # rows stored before boxes existed carry no crop
        pos = {f: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for f, b in bx.items()}
        for k, f in enumerate(frames):
            tk = c["tokens"][k]
            if isinstance(tk, tuple) and not tk[1] and all(claims[k][l] == 1 for l in tk[0]):
                m = np.isin(seg(f), [track_of[l] for l in tk[0]])
                if m.any():
                    pos[f] = np.array(ndimage.center_of_mass(m))
        own.append(pos)
        boxed.append(bx)

    pol = cfg.policy()
    r2 = pol.px("apply.missed_disk_radius") ** 2
    move = pol.get("apply.move_partial")  # bracketed | any | never
    # a mask of a cell's size is removed as "not a cell" only when the answer is this sure (small scraps are
    # removed as answered); without the policy keys every spurious mask is removed
    big_conf = pol.get("apply.spurious_cell_confidence", 0.0)
    big_area = np.pi / 4 * pol.px("apply.spurious_cell_size") ** 2 if pol.get("apply.spurious_cell_size", None) else np.inf

    def bracketed(i, f):  # positions of the cell exist on both sides of frame f
        return any(j < f for j in own[i]) and any(j > f for j in own[i])

    def where(i, f):
        pos = own[i]
        if f in pos:
            return pos[f]
        before = [j for j in pos if j < f]; after = [j for j in pos if j > f]
        if before and after:
            a, b = max(before), min(after)
            return pos[a] + (f - a) / (b - a) * (pos[b] - pos[a])
        if before or after:
            return pos[max(before)] if before else pos[min(after)]
        return None

    out, desc, removed = {}, {}, {}
    spur = spurious(answer, set(track_of), t, set(frames))
    for i, cid in enumerate(ids):
        desc[cid] = {"conf": cells[i]["conf"], "note": cells[i]["note"]}
    for k, f in enumerate(frames):
        base = seg(f)
        lab = np.zeros(base.shape, object)
        lab[:] = 0
        claimed = set()
        kinds = {}
        for i, c in enumerate(cells):
            tk = c["tokens"][k]
            if tk == "?":
                p = where(i, f)
                if p is not None:
                    yy, xx = np.ogrid[:base.shape[0], :base.shape[1]]
                    disk = ((yy - p[0]) ** 2 + (xx - p[1]) ** 2 <= r2) & (base == 0)
                    lab[disk] = ids[i]
                    kinds[ids[i]] = ("missed", [])
            elif isinstance(tk, tuple):
                ls = [track_of[l] for l in tk[0]]
                claimed.update(ls)
                shared = [l for l in tk[0] if claims[k][l] > 1]
                mine = np.isin(base, [track_of[l] for l in tk[0] if claims[k][l] == 1])
                p = where(i, f) if tk[1] and not shared and mine.any() and (move == "any" or move == "bracketed" and bracketed(i, f)) else None
                if p is not None:  # a mask covering only part of the cell: move it to where the cell is
                    yy, xx = np.nonzero(mine)
                    dy, dx = np.round(p - np.array([yy.mean(), xx.mean()])).astype(int)
                    yy, xx = np.clip(yy + dy, 0, base.shape[0] - 1), np.clip(xx + dx, 0, base.shape[1] - 1)
                    mine = np.zeros(base.shape, bool); mine[yy, xx] = True
                lab[mine] = ids[i]
                kinds[ids[i]] = ("merge" if len(ls) > 1 else "partial" if tk[1] else "split" if shared else "mask", ls)
        # masks claimed by several cells: nearest-seed division
        for k_l, n in claims[k].items():
            if n < 2:
                continue
            owners = [i for i, c in enumerate(cells) if isinstance(c["tokens"][k], tuple) and k_l in c["tokens"][k][0]]
            m = base == track_of[k_l]
            yy, xx = np.nonzero(m)
            seeds = []
            for i in owners:
                p = where(i, f)
                seeds.append(p if p is not None else np.array(ndimage.center_of_mass(m)))
            d = np.stack([(yy - s[0]) ** 2 + (xx - s[1]) ** 2 for s in seeds])
            win = d.argmin(0)
            for j, i in enumerate(owners):
                lab[yy[win == j], xx[win == j]] = ids[i]
                kinds[ids[i]] = ("split", [track_of[k_l]])
        # everything nobody claimed keeps its tracker identity, except masks that are not cells
        gone = {track_of[x] for x, c in spur.get(f, {}).items() if c >= big_conf or (base == track_of[x]).sum() < big_area} - claimed
        if gone:
            removed[f] = sorted(gone)
        for l in np.unique(base):
            if l and int(l) not in claimed and int(l) not in gone:
                m = (base == l) & (lab == 0)
                lab[m] = int(l) if int(l) not in ids else f"{int(l)}·"
        out[f] = (lab, kinds)
    # after the window: the track a cell occupies alone in the last frame continues under the cell's id
    after = {}
    k = len(frames) - 1
    for i, c in enumerate(cells):
        tk = c["tokens"][k]
        if isinstance(tk, tuple) and len(tk[0]) == 1 and claims[k][tk[0][0]] == 1:
            after[track_of[tk[0][0]]] = ids[i]
    before = {}
    for i, c in enumerate(cells):
        tk = c["tokens"][0]
        if isinstance(tk, tuple) and len(tk[0]) == 1 and claims[0][tk[0][0]] == 1:
            before[track_of[tk[0][0]]] = ids[i]
    return out, desc, {"after": after, "before": before, "ids": ids, "removed": removed, "boxes": dict(zip(ids, boxed)),
                       "parents": {ids[i]: ids[m] for i, m in enumerate(mother) if m is not None}}


NAMES = {}  # int label -> name, for cells whose id is not a track id (e.g. "63′")


def to_int(v):
    if isinstance(v, (int, np.integer)):
        return int(v)
    i = 10**6 + int(hashlib.sha256(str(v).encode()).hexdigest()[:6], 16)
    NAMES[i] = str(v)
    return i


def as_int(lab):
    """Relabelled image (ints and strings such as '573′') -> int labels, the same value giving the same int."""
    out = np.zeros(lab.shape, np.int64)
    for v in dict.fromkeys(lab.ravel().tolist()):
        if v != 0:
            out[lab == v] = to_int(v)
    return out


def _family(cells):
    """Row index -> the rows a "mother" statement ties it to (its mother, its daughters): a division is one statement,
    kept or left out as a whole."""
    fam = {}
    for i, c in enumerate(cells):
        m = row_no(c.get("mother"))
        if m is not None and 1 <= m <= len(cells) and m - 1 != i:
            fam.setdefault(i, set()).add(m - 1); fam.setdefault(m - 1, set()).add(i)
    return fam


def _rows(cells, keep):
    """The rows in keep, "mother" renumbered to the rows that are left."""
    at = {i: n for n, i in enumerate(sorted(keep), 1)}
    return [dict(c, mother=at.get((row_no(c["mother"]) or 0) - 1)) if "mother" in c else c for i, c in enumerate(cells) if i in keep]


def scoped(row):
    """A root window with row["scope"] == "track" is cut to its flagged tracks (track_scoped). A continuation may only change the cells it was opened for: keep the answer's cells whose tokens in
    the settled frames include a focus letter, the cells that share a mask with a kept cell in some frame
    (the cells they merge with or split from) and have a mask in every settled frame (a continuation adds no
    cell to frames already decided), the mothers and daughters of kept cells, and spurious masks of focus letters."""
    ans = row.get("answer") or {}
    if not row.get("focus_letters"):
        return ans
    if not row.get("settled") or row.get("planned"):   # a planned window is flagged like a root window
        return track_scoped(ans, row["focus_letters"]) if row.get("scope") == "track" else ans
    focus = set(row["focus_letters"])
    ks = [k for k, f in enumerate(row["frames"]) if row["settled"][0] <= f <= row["settled"][1]]
    cells = ans.get("cells") or []
    toks = [[set(t.replace("*", "").split("+")) - {"?", "-"} for t in str(c.get("masks", "")).split()] for c in cells]
    keep = {i for i, t in enumerate(toks) if any(k < len(t) and t[k] & focus for k in ks)}
    fam, grew = _family(cells), True
    while grew:
        grew = False
        for i, t in enumerate(toks):
            if i not in keep and all(k < len(t) and t[k] for k in ks) and \
                    any(k < len(toks[j]) and t[k] & toks[j][k] for j in keep for k in range(len(t))):
                keep.add(i); grew = True
        for i in list(keep):
            if fam.get(i, set()) - keep:
                keep |= fam[i]; grew = True
    return dict(ans, cells=_rows(cells, keep),
                spurious=[x for x in ans.get("spurious") or [] if str(x.get("mask")) in focus])


def kept(out, row):
    """The frames a row's answer changes ({frame: ...} as apply returns them): all of its window, but a planned window
    (row["planned"], harness.chain.planned) leaves its settled frames as the window before decided them, so every
    frame of a long event is decided by one window."""
    if row.get("planned") and row.get("settled"):
        return {f: v for f, v in out.items() if f > row["settled"][1]}
    return out


def track_scoped(ans, focus_letters):
    """A track-level answer (answer.scope: track) changes only the flagged tracks: keep the cells that have a focus
    letter in some frame, the cells sharing a mask with a kept cell in some frame (the cells they merge with or split
    from), the mothers and daughters of kept cells, and spurious masks of focus letters; every other cell keeps the
    tracker's masks and links."""
    focus = set(focus_letters)
    cells = ans.get("cells") or []
    toks = [[set(t.replace("*", "").split("+")) - {"?", "-"} for t in str(c.get("masks", "")).split()] for c in cells]
    keep = {i for i, t in enumerate(toks) if any(x & focus for x in t)}
    fam, grew = _family(cells), True
    while grew:
        grew = False
        for i, t in enumerate(toks):
            if i not in keep and any(k < len(toks[j]) and t[k] & toks[j][k] for j in keep for k in range(len(t))):
                keep.add(i); grew = True
        for i in list(keep):
            if fam.get(i, set()) - keep:
                keep |= fam[i]; grew = True
    return dict(ans, cells=_rows(cells, keep),
                spurious=[x for x in ans.get("spurious") or [] if str(x.get("mask")) in focus])


def corrected(prev, out, ext, frames):
    """Labels per frame after applying one answer on top of prev: the window frames as answered, frames after
    (before) it with the tracks that the cells occupy at the window's last (first) frame renamed to the cells.
    A rename stops at the first frame beyond the window where its target id is still another cell's track: there
    the answer's story contradicts the tracker, and carrying it on would merge two cells under one id in every
    later frame (a wrong relabel then costs one id switch, not a missed cell per frame)."""
    lo, hi, cache, stop = min(frames), max(frames), {}, {}
    def beyond(f):
        side, remap = ("after", ext["after"]) if f > hi else ("before", ext["before"])
        base = prev(f)
        present = set(np.unique(base).tolist())
        res = base.astype(np.int64)  # ids of renamed cells do not fit the tracker's uint16
        for k, v in remap.items():
            ki, vi = to_int(k), to_int(v)
            if ki == vi or (side, ki) in stop:
                continue
            if ki in present and vi in present:
                stop[(side, ki)] = f
                continue
            res[base == ki] = vi
        return res
    def fn(f):
        if f not in cache:
            if f in out:
                cache[f] = as_int(out[f][0])
            elif lo <= f <= hi:
                cache[f] = prev(f).astype(np.int64)
            else:
                for g in (range(hi + 1, f) if f > hi else range(lo - 1, f, -1)):  # outward from the edge: stops in order
                    fn(g)
                cache[f] = beyond(f)
        return cache[f]
    return fn


def pure_relabel(answer):
    """True when the answer only moves letters between cells: no partial, fragment, missed or shared mask, no division."""
    if any(c.get("mother") is not None for c in (answer or {}).get("cells") or []):
        return False
    cells = [str(c.get("masks", "")).split() for c in (answer or {}).get("cells") or []]
    if not cells or any(t == "?" or "*" in t or "+" in t for c in cells for t in c):
        return False
    for k in range(max(len(c) for c in cells)):
        col = [c[k] for c in cells if k < len(c) and c[k] != "-"]
        if len(col) != len(set(col)):
            return False
    return True
