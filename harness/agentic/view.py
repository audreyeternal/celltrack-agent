"""Images for the agentic tools: a region of one frame at any scale, the current tracking's outlines with track ids,
and a ruler in image pixels on the top and left edge, so that every picture is read in the one coordinate system
the tools take (x right, y down, pixels of the original image)."""
import cv2, numpy as np

from .. import render as R

AMBER, CYAN, MAGENTA, GREEN = (0, 190, 255), (255, 220, 0), (255, 60, 255), (90, 230, 90)
FONT = cv2.FONT_HERSHEY_DUPLEX
TOP, LEFT = 20, 40           # ruler bands
TRACK_COLOURS = [(255, 220, 0), (90, 230, 90), (80, 120, 255), (255, 120, 220), (60, 220, 255), (255, 160, 60)]


def clip_box(box, H, W, min_side=24):
    x0, y0, x1, y1 = (float(v) for v in box)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    for _ in range(2):   # grow a too small box around its centre, then keep it inside the image
        if x1 - x0 < min_side:
            c = (x0 + x1) / 2; x0, x1 = c - min_side / 2, c + min_side / 2
        if y1 - y0 < min_side:
            c = (y0 + y1) / 2; y0, y1 = c - min_side / 2, c + min_side / 2
        if x0 < 0: x0, x1 = 0, x1 - x0
        if y0 < 0: y0, y1 = 0, y1 - y0
        if x1 > W: x0, x1 = x0 - (x1 - W), W
        if y1 > H: y0, y1 = y0 - (y1 - H), H
        x0, y0 = max(0, x0), max(0, y0)
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def square(cx, cy, side, H, W):
    return clip_box((cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2), H, W)


def _text(canvas, text, org, scale=0.5, colour=(255, 255, 255)):
    cv2.putText(canvas, text, org, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, org, FONT, scale, colour, 1, cv2.LINE_AA)


def _labels(canvas, lab, names, colours, scale=0.5):
    """Each name next to its mask, where it covers neither a cell nor another name (the placement of harness.render)."""
    h, w = lab.shape
    occupied = lab > 0
    placed = []
    for i, name in sorted(names.items(), key=lambda kv: str(kv[1])):
        ys, xs = np.nonzero(lab == i)
        if not ys.size:
            continue
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        (tw, th), _ = cv2.getTextSize(name, FONT, scale, 1)
        cands = ((bx1 + 5, by0 - 4), (bx1 + 5, by0 + th + 5), (bx0 - tw - 5, by0 - 4), (bx0 - tw - 5, by0 + th + 5),
                 (bx0, by0 - 8), (bx0, by1 + th + 8), (bx1 + 5, (by0 + by1 + th) // 2), (bx0 - tw - 5, (by0 + by1 + th) // 2))
        chosen = None
        for ox, oy in cands:
            if ox < 2 or oy - th < 2 or ox + tw > w - 2 or oy > h - 2:
                continue
            box = (ox - 2, oy - th - 2, ox + tw + 2, oy + 2)
            if occupied[max(0, box[1]):box[3], max(0, box[0]):box[2]].any():
                continue
            if any(not (box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3]) for p in placed):
                continue
            chosen = (ox, oy, box)
            break
        if chosen is None:
            ox, oy = min(max(2, bx1 + 5), w - tw - 3), max(by0 - 4, th + 3)
            chosen = (ox, oy, (ox - 2, oy - th - 2, ox + tw + 2, oy + 2))
        _text(canvas, name, chosen[:2], scale, colours.get(i, (255, 255, 255)))
        placed.append(chosen[2])


def _ruler(canvas, x0, y0, x1, y1, s):
    """Bands on the top and left of canvas with ticks at round image-pixel coordinates."""
    h, w = canvas.shape[:2]
    out = np.full((h + TOP, w + LEFT, 3), 18, np.uint8)
    out[TOP:, LEFT:] = canvas
    step = next(v for v in (5, 10, 20, 25, 50, 100, 200, 500) if v * s >= 58)
    for X in range(-(-x0 // step) * step, x1 + 1, step):
        px = LEFT + int(round((X - x0) * s))
        if px > w + LEFT - 2:
            continue
        cv2.line(out, (px, TOP - 5), (px, TOP - 1), (200, 200, 200), 1)
        cv2.putText(out, str(X), (min(px + 2, w + LEFT - 30), TOP - 7), FONT, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
    for Y in range(-(-y0 // step) * step, y1 + 1, step):
        py = TOP + int(round((Y - y0) * s))
        if py > h + TOP - 2:
            continue
        cv2.line(out, (LEFT - 5, py), (LEFT - 1, py), (200, 200, 200), 1)
        cv2.putText(out, str(Y), (2, min(py + 11, h + TOP - 2)), FONT, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(out, "x", (LEFT - 12, TOP - 7), FONT, 0.36, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.putText(out, "y", (2, TOP - 7), FONT, 0.36, (140, 140, 140), 1, cv2.LINE_AA)
    return out


def header(img, text):
    band = np.full((26, img.shape[1], 3), 18, np.uint8)
    cv2.putText(band, text, (6, 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def view(state, f, box, long_side=640, masks=True, focus=(), temps=(), marks=(), paths=(), title=None, dim=1.0, colours=None):
    """Frame f, region box = (x0, y0, x1, y1) in image pixels, the longer side long_side px.
    masks: outline the current tracking's detections with their track ids (focus ids in cyan, the others amber, or
    per-track BGR colours when `colours` dict is given); a track the tracking has as a daughter is labelled with her
    mother's number too (155<92).
    temps: [(name, bool full-frame mask)] in magenta. marks: [(x, y, text, colour)]. paths: [(colour, [(x, y, text)])]
    polylines with a dot at each point. -> (BGR image with ruler and header, scale)."""
    x0, y0, x1, y1 = clip_box(box, state.H, state.W)
    raw = state.image(f)[y0:y1, x0:x1]
    s = long_side / max(raw.shape)
    size = (max(1, round(raw.shape[1] * s)), max(1, round(raw.shape[0] * s)))
    g = cv2.resize(R._stretch(raw), size, interpolation=cv2.INTER_CUBIC)
    if dim != 1.0:
        g = (g * dim).astype(np.uint8)
    canvas = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if masks:
        lab = cv2.resize(state.labels(f)[y0:y1, x0:x1].astype(np.int32), size, interpolation=cv2.INTER_NEAREST)
        ids = [int(i) for i in np.unique(lab) if i]
        focus = {int(i) for i in focus}
        cmap = {int(k): v for k, v in (colours or {}).items()}
        for i in ids:
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, cs, -1, (0, 0, 0), 3, cv2.LINE_AA)
            col = cmap.get(i, CYAN if i in focus else AMBER)
            thick = 2 if (i in cmap or i in focus) else 1
            cv2.drawContours(canvas, cs, -1, col, thick, cv2.LINE_AA)
        par = getattr(state, "parent", None) or {}
        lcol = {i: cmap[i] if i in cmap else CYAN for i in ids if i in cmap or i in focus}
        _labels(canvas, lab, {i: f"{i}<{par[i]}" if i in par else str(i) for i in ids}, lcol)
    for name, m in temps:
        big = cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, cs, -1, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.drawContours(canvas, cs, -1, MAGENTA, 2, cv2.LINE_AA)
        ys, xs = np.nonzero(big)
        if ys.size:
            _text(canvas, name, (min(int(xs.max()) + 4, size[0] - 30), min(int(ys.max()) + 14, size[1] - 4)), 0.5, MAGENTA)
    to = lambda x, y: (int(round((x - x0) * s)), int(round((y - y0) * s)))
    for colour, pts in paths:
        pp = [to(x, y) for x, y, _ in pts]
        for a, b in zip(pp, pp[1:]):
            cv2.line(canvas, a, b, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.line(canvas, a, b, colour, 1, cv2.LINE_AA)
        for p, (_, _, t) in zip(pp, pts):
            cv2.circle(canvas, p, 3, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, p, 2, colour, -1, cv2.LINE_AA)
            if t:
                _text(canvas, t, (p[0] + 5, p[1] - 4), 0.4, colour)
    for x, y, text, colour in marks:
        p = to(x, y)
        cv2.drawMarker(canvas, p, (0, 0, 0), cv2.MARKER_TILTED_CROSS, 13, 4)
        cv2.drawMarker(canvas, p, colour, cv2.MARKER_TILTED_CROSS, 13, 2)
        if text:
            _text(canvas, text, (p[0] + 8, p[1] + 4), 0.45, colour)
    out = _ruler(canvas, x0, y0, x1, y1, s)
    return header(out, title or f"frame {f}"), s


def sheet(images, cols=3, pad=6):
    """Images tiled into one, in reading order."""
    h, w = max(i.shape[0] for i in images), max(i.shape[1] for i in images)
    rows = -(-len(images) // cols)
    out = np.full((rows * (h + pad) - pad, min(cols, len(images)) * (w + pad) - pad, 3), 0, np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        out[r * (h + pad):r * (h + pad) + im.shape[0], c * (w + pad):c * (w + pad) + im.shape[1]] = im
    return out
