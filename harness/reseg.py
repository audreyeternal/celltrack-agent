"""Redrawing cells from boxes (L0): the composed tracking decides who is who, SAM2 decides the pixels.

A box says the cell's outline is wrong in that frame. Where answers drew boxes around a cell, SAM2's image predictor
redraws the cell one frame at a time between its first and last box and reseg.reach frames beyond (reseg.redraw: span;
a track boxed by several chains is redrawn in one stretch per chain, prompts' "stretches", so that frames between two
distant events are never redrawn), or there only the masks the answers had to make up for it (divided, joined, moved
or added: the frames in "redraw"; reseg.redraw: made). Each frame is prompted by the answer's box where there is one
and elsewhere by the box of the track's current mask (+2 px), on the box and reseg.margin around it, with a negative
point in every other cell lying mostly inside the box (reseg.negatives: the composition says it is another cell, and
a box is rarely tight enough to leave it out). Frames where the answers read the cell as right ("anchors": one mask of
its own, unboxed) keep their masks (reseg.anchors).

On the three test wells (round 1 + round 2 of the agent, reseg.redraw: made) it did not pay: 361 errors by cause
without redrawing, 377 with (SAM2 video mode 381 and micro-SAM 391, both removed).

SAM2's mask is filled and keeps only its pieces of at least reseg.min_piece of its largest one (1: the largest
alone); where two redrawn cells claim a pixel, the higher logit wins, and a track's claims in one frame (two
stretches that overlap there) are one cell. After writing back (neighbours can cut a redrawn mask) each redrawn cell
is cut to its pieces the same way. A frame where SAM2 draws nothing keeps its old masks. There is no check of size
or position: on 08_C4 such checks threw away more good masks than bad ones.

The redrawn mask changes pixels, not identities. A track is redrawn only in frames where the composed tracking has
it (a missed cell the answers saw has a node there too): one answer's cell can end up in several tracks, and a
track drawn on beyond its own frames would be a second mask on a cell another track already holds. The redrawn
mask replaces the track's own mask in the frame (the composition has decided that mask is this cell, wherever
it lies) and the masks it covers at least half of (the cell's fragments, a duplicate), and takes only background
and those masks: a mask it covers less of is a neighbour and keeps all its pixels (a merged mask is a neighbour
only once the composition has divided it).

  labels, rep = reseg(labels, prompts)     prompts: {track: {"boxes": {frame: (y0, x0, y1, x1)}, "anchors": [frame],
                                           "redraw": [frame], "stretches": [[frame]]}}, boxes in full-frame pixels
segment() is the same predictor for the agent's segment tool (harness.agent, the annotation page).
Needs sam2 and torch; the checkpoint is <project>/models/<reseg.model>.pt.
"""
import time
import numpy as np, tifffile
from scipy import ndimage

from . import config as cfg

CONFIGS = {"sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml"}
def pieces(m, keep):
    """The connected pieces of m at least keep x the area of its largest one."""
    lab, n = ndimage.label(m)
    if n < 2:
        return m
    size = ndimage.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.flatnonzero(size >= keep * size.max()))


def others(lab, tid, box, y0, x0):
    """[(y, x)] in the crop at (y0, x0): the most interior pixel of every other mask lying >= 50% inside the box."""
    a, b, c, d = int(box[0]), int(box[1]), int(box[2]) + 1, int(box[3]) + 1
    ids, n = np.unique(lab[a:c, b:d], return_counts=True)
    out = []
    for v, k in zip(ids.tolist(), n.tolist()):
        m = lab == v
        if v and v != tid and k >= 0.5 * m.sum():
            y, x = np.unravel_index(np.argmax(ndimage.distance_transform_edt(m)), m.shape)
            out.append((y - y0, x - x0))
    return out


def to_u8(im):
    """A frame as SAM2 takes it: uint8 as it is (the ComplexEye frames), anything else stretched to its 0.5-99.5%."""
    if im.dtype == np.uint8:
        return im
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, (0.5, 99.5))
    return (np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def reseg(labels, prompts):
    card, pol = cfg.card(), cfg.policy()
    reach, keep = pol.frames("reseg.reach"), pol.get("reseg.min_piece")
    frames = sorted(labels)
    H, W = labels[frames[0]].shape
    cache = {}
    def image(f):
        if f not in cache:
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
            cache[f] = to_u8(tifffile.imread(card.images_dir / f"t{f:03d}.tif"))
        return cache[f]
    rep = {"tracks": 0, "runs": 0, "frames": 0, "negatives": 0, "empty": 0, "from_answer_box": 0}
    seen = set()
    claims = {}                          # frame -> [(track, y0, x0, logits)]
    present = {f: set(np.unique(labels[f]).tolist()) for f in frames}
    t0, items = time.time(), sorted(prompts.items())
    step = max(1, len(items) // 20)
    for i, (tid, p) in enumerate(items):
        if i % step == 0:                # progress, flushed: SAM2 one frame at a time is the slow part of a composition
            print(f"{time.strftime('%H:%M:%S')} reseg: track {i}/{len(items)}, {rep['frames']} frames redrawn ({time.time() - t0:.0f} s)", flush=True)
        anchors = set(p.get("anchors", ()) if pol.get("reseg.anchors") else ()) - set(p["boxes"])
        for stretch in p.get("stretches") or [sorted(p["boxes"])]:   # one run per chain that boxed the track
            bx = {f: p["boxes"][f] for f in stretch}
            fb = sorted(bx)
            todo = {f for f in (p["redraw"] if pol.get("reseg.redraw") == "made" else frames)
                    if (any(abs(f - g) <= reach for g in fb) or fb[0] <= f <= fb[-1]) and f not in anchors and tid in present[f]}
            if not todo:
                continue
            rep["runs"] += 1
            for f, y0, x0, lg in _image_frames(tid, bx, todo, frames, labels, rep, image):
                m = pieces(ndimage.binary_fill_holes(lg > 0), keep)
                if not m.any():
                    rep["empty"] += 1
                    continue
                claims.setdefault(f, []).append((tid, y0, x0, np.where(m, np.maximum(lg, 1e-3), 0)))
                rep["frames"] += 1
                if tid not in seen:
                    rep["tracks"] += 1; seen.add(tid)
    return _write_back(labels, claims, keep), rep


def _image_frames(tid, bx, todo, frames, labels, rep, image):
    """SAM2's image predictor, one frame at a time -> (frame, y0, x0, logits) for the frames to redraw."""
    pol = cfg.policy()
    H, W = labels[frames[0]].shape
    pad = pol.px("reseg.margin")
    out = []
    for f in sorted(todo):
        if f in bx:
            b = bx[f]; rep["from_answer_box"] += 1
        else:
            ys, xs = np.nonzero(labels[f] == tid)
            b = (ys.min() - 2, xs.min() - 2, ys.max() + 2, xs.max() + 2)
        y0, x0 = max(0, int(b[0] - pad)), max(0, int(b[1] - pad))
        y1, x1 = min(H, int(b[2] + pad) + 1), min(W, int(b[3] + pad) + 1)
        neg = others(labels[f], tid, b, y0, x0) if pol.get("reseg.negatives") else []
        rep["negatives"] += len(neg)
        out.append((f, y0, x0, _image_logits(image(f)[y0:y1, x0:x1], (b[0] - y0, b[1] - x0, b[2] - y0, b[3] - x0), neg)))
    return out


def _write_back(labels, claims, keep):
    """Claims {frame: [(track, y0, x0, logits)]} onto the labels: per pixel the highest logit wins; a track's claims in
    one frame are one cell; it replaces its own mask and the masks it covers at least half of."""
    out = dict(labels)
    for f, cl in claims.items():
        base = labels[f]
        best, win = np.zeros(base.shape, np.float32), np.zeros(base.shape, np.int32)
        for i, (tid, y0, x0, lg) in enumerate(cl):
            h, w = lg.shape
            sub, wsub = best[y0:y0 + h, x0:x0 + w], win[y0:y0 + h, x0:x0 + w]
            m = lg > sub
            sub[m], wsub[m] = lg[m], i + 1
        ids, area = np.unique(base, return_counts=True)
        area = dict(zip(ids.tolist(), area.tolist()))
        lab, redrawn = base.copy(), {c[0] for c in cl}
        group = {}
        for i, (tid, *_) in enumerate(cl):
            group.setdefault(tid, []).append(i + 1)
        for tid, idx in group.items():
            m = np.isin(win, idx)
            ts, n = np.unique(base[m], return_counts=True)
            gone = [t for t, c in zip(ts.tolist(), n.tolist()) if t and t not in redrawn and c >= 0.5 * area[t]] + [tid]
            lab[np.isin(lab, gone)] = 0
            lab[m & ((base == 0) | np.isin(base, gone))] = tid
        for tid in redrawn:
            m = lab == tid
            lab[m & ~pieces(m, keep)] = 0
        out[f] = lab
    return out


# ---- SAM2's image predictor: reseg above and the segment tool of harness.agent

_img_pred, _emb = {}, {}
EMB_CACHE = 16          # image embeddings kept (one per frame of the region looked at)


def image_predictor():
    """SAM2's image predictor on the policy's checkpoint, on $HARNESS_SAM_DEVICE (default cuda, cpu when no GPU)."""
    import os, torch
    name = cfg.policy().get("reseg.model")
    dev = os.environ.get("HARNESS_SAM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if (name, dev) not in _img_pred:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _img_pred[(name, dev)] = SAM2ImagePredictor(build_sam2(CONFIGS[name], str(cfg.ROOT / "models" / f"{name}.pt"), device=dev))
    return _img_pred[(name, dev)]


def _autocast(pred):
    import torch
    return torch.autocast("cuda", dtype=torch.bfloat16) if pred.device.type == "cuda" else torch.autocast("cpu", enabled=False)


def _image_logits(image, box, neg):
    """SAM2's logits on one uint8 crop, prompted by a box (y0, x0, y1, x1) and negative points [(y, x)] in it."""
    import torch
    pred = image_predictor()
    with torch.inference_mode(), _autocast(pred):
        pred.set_image(np.stack([image] * 3, -1))
        m, _, _ = pred.predict(point_coords=np.array([(x, y) for y, x in neg], np.float32) if neg else None,
                               point_labels=np.zeros(len(neg), np.int32) if neg else None,
                               box=np.array([box[1], box[0], box[3], box[2]], np.float32), multimask_output=False, return_logits=True)
    return np.asarray(m[0], np.float32)


def segment(image, key, box, pos=(), neg=()):
    """SAM2 on one grayscale uint8 image (cached by key): box (y0, x0, y1, x1) and points [(y, x)] in its pixels ->
    (filled bool mask, keeping its largest piece; SAM2's score)."""
    import torch
    pred = image_predictor()
    with torch.inference_mode(), _autocast(pred):
        if key in _emb:
            pred._features, pred._orig_hw, pred._is_image_set = *_emb[key], True
        else:
            pred.set_image(np.stack([image] * 3, -1))
            _emb[key] = (pred._features, pred._orig_hw)
            while len(_emb) > EMB_CACHE:
                _emb.pop(next(iter(_emb)))
        pts = [(x, y) for y, x in pos] + [(x, y) for y, x in neg]
        y0, x0, y1, x1 = box
        masks, scores, _ = pred.predict(point_coords=np.array(pts, np.float32) if pts else None,
                                        point_labels=np.array([1] * len(pos) + [0] * len(neg), np.int32) if pts else None,
                                        box=np.array([x0, y0, x1, y1], np.float32), multimask_output=False)
    m = ndimage.binary_fill_holes(masks[0] > 0)
    return (pieces(m, 1.0) if m.any() else m), float(scores[0])
