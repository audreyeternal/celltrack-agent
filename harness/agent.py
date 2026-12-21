"""Evidence tools for an event window (L0), and a tool loop that works with any OpenAI-style chat endpoint
(OpenRouter, a local vLLM server).

The window's panels show the tracker's outlines over a crop upscaled to 768 px, so a zoom into a panel adds no
information. These tools bring what the panels cannot show:
  look(offset)              the region at any frame, also beyond the window, with the tracker's outlines (letters
                            only for tracks of the window): where a cell came from, where it goes
  zoom(offset, box, ...)    part of a frame at the microscope's own pixels, contrast-stretched, without outlines
                            unless asked: the boundary an outline hides, a faint cell nobody segmented
  track(letter)             a track's whole life: where it starts and ends beyond the window, and which tracks
                            start or end near those ends (a hand-over, a missed frame, a cell leaving the field)
  segment(offset, box, ...) SAM2 on one frame from a box and points: the cell's mask, its area and the tracker masks
                            it covers (TOOLS_EDIT: used by the annotation page, harness.annotate, not yet by runs)
  outline(offset, points)   a hand-drawn polygon, shown and described the same way
"""
import json, re
import cv2, numpy as np
from . import config as cfg
from . import render as R
from .data import frame_stats, seg_of, track_ranges
from .prompt import FOCUS_COLOUR, meta_of

LOOK_REACH = 12        # frames beyond the window edge look() may show
ZOOM_PX = 512          # longest side of a zoom image

TOOLS = [
    {"type": "function", "function": {
        "name": "look",
        "description": "Show the window's region at one frame, including frames beyond the window, with the tracker's "
                       "outlines; masks of tracks of the window carry their letter, others are outlined without one.",
        "parameters": {"type": "object", "properties": {
            "offset": {"type": "integer", "description": "frame offset from t"}}, "required": ["offset"]}}},
    {"type": "function", "function": {
        "name": "zoom",
        "description": "Show part of one frame at the microscope's own resolution, contrast-stretched, without outlines "
                       "unless outlines is true. box = [x0, y0, x1, y1] as fractions of the panel width (as the centres "
                       "in the table).",
        "parameters": {"type": "object", "properties": {
            "offset": {"type": "integer", "description": "frame offset from t"},
            "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "outlines": {"type": "boolean"}}, "required": ["offset", "box"]}}},
    {"type": "function", "function": {
        "name": "track",
        "description": "Where a track of the window starts and ends over the whole movie, and which tracks start or end "
                       "near its first and last mask.",
        "parameters": {"type": "object", "properties": {
            "letter": {"type": "string"}}, "required": ["letter"]}}},
]

# Tools that draw a cell (2026-11-06, human trajectories first: harness.annotate): not in TOOLS yet, so runs with
# tools keep their tool list until a model is trained on them.
EDIT_COLOUR = (255, 60, 255)   # magenta, BGR
TOOLS_EDIT = [
    {"type": "function", "function": {
        "name": "segment",
        "description": "Run SAM2 on one frame of the window's region, prompted by a box around one cell and optional "
                       "points: inside the cell (points) and on what is not this cell (negatives), all as fractions of "
                       "the panel width. Shows the frame with the tracker's outlines and SAM2's mask in magenta, and says "
                       "its area and which tracker masks it covers.",
        "parameters": {"type": "object", "properties": {
            "offset": {"type": "integer", "description": "frame offset from t"},
            "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            "negatives": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}},
            "required": ["offset", "box"]}}},
    {"type": "function", "function": {
        "name": "outline",
        "description": "Draw one cell's outline by hand on one frame: the polygon's corners [[x, y], ...] as fractions "
                       "of the panel width, at least 3. Shown over the frame as segment shows SAM2's mask.",
        "parameters": {"type": "object", "properties": {
            "offset": {"type": "integer", "description": "frame offset from t"},
            "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "minItems": 3}},
            "required": ["offset", "points"]}}},
]

TOOLS_TEXT = ("Every frame of the window is shown above. When the images leave a cell's story open, tools can fetch "
              "more evidence: look(offset) shows the region at any frame from t{lo:+d} to t{hi:+d}, also beyond the "
              "window; zoom(offset, box, outlines) shows part of a frame at the microscope's own resolution, without "
              "outlines; track(letter) tells where a track starts and ends beyond the window and what starts or ends "
              "next to it then. At most {nv} tool calls; skip them when the window already decides everything. For "
              "each listed cell, note gives the evidence (frames, what you saw) and confidence your probability that "
              "its tokens are exactly right.")


VERIFY_TEXT = ("Every frame of the window is shown above. A first answer to this window, made from these images alone, is:\n"
               "{draft}\n"
               "Check it before you answer. Where the images leave a cell's story open, tools fetch more evidence: "
               "look(offset) shows the region at any frame from t{lo:+d} to t{hi:+d}, also beyond the window; zoom(offset, "
               "box, outlines) shows part of a frame at the microscope's own resolution, without outlines; track(letter) "
               "tells where a track starts and ends beyond the window and what starts or ends next to it then. At most {nv} "
               "tool calls. Then give the final JSON: keep what the evidence supports, change or drop what it contradicts, "
               "add what the first answer missed. For each listed cell, note gives the evidence (frames, what you saw) and "
               "confidence your probability that its tokens are exactly right.")


class Window:
    """The tools' view of one event window: e (t, frames, crop, focus, id) and the prompt's letter map."""

    def __init__(self, e, letter):
        self.e, self.letter = e, {int(k): v for k, v in letter.items()}
        self.label = {v: k for k, v in self.letter.items()}
        self.meta = meta_of(e)
        self.n = cfg.card().n_frames
        self.lo, self.hi = max(0, e["frames"][0] - LOOK_REACH), min(self.n - 1, e["frames"][1] + LOOK_REACH)

    def off(self, args, key="offset"):
        f = self.e["t"] + int(round(float(args.get(key, 0))))
        if not self.lo <= f <= self.hi:
            raise ValueError(f"offset {f - self.e['t']:+d} is outside t{self.lo - self.e['t']:+d}..t{self.hi - self.e['t']:+d}")
        return f

    def look(self, args):
        f = self.off(args)
        canvas = self.panel(f)
        off = f - self.e["t"]
        inside = self.e["frames"][0] <= f <= self.e["frames"][1]
        img = np.vstack([R.header(canvas.shape[1], f"frame t{off:+d}" + ("" if inside else " (beyond the window)")), canvas])
        return f"Frame t{off:+d}, tracker outlines.", img

    def panel(self, f):
        """Frame f of the region with the tracker's outlines, as look() shows it (no header)."""
        image, mask = R.load_frame(self.meta, f)
        panel = R.Panel(image, mask, {l: v for l, v in self.letter.items() if (mask == l).any()})
        canvas = R.draw_outlines(panel, R.SOURCE_COLOUR)
        other = np.isin(mask, list(panel.display), invert=True) & (mask > 0)
        cs, _ = cv2.findContours(other.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, cs, -1, R.SOURCE_COLOUR, 1, cv2.LINE_AA)
        for l in self.e["focus"]:
            cs, _ = cv2.findContours((mask == l).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, cs, -1, FOCUS_COLOUR, 2, cv2.LINE_AA)
        R.draw_labels(canvas, panel)
        return canvas

    def crop_image(self, f):
        """Frame f of the region at the microscope's own pixels, contrast-stretched as the panels are."""
        cy0, cx0, cy1, cx1 = self.e["crop"]
        card = cfg.card()
        import tifffile
        return R._stretch(tifffile.imread(card.images_dir / f"t{f:03d}.tif")[cy0:cy1, cx0:cx1])

    def side(self):
        return self.e["crop"][2] - self.e["crop"][0]

    def points(self, v, name, at_least=0):
        """[[x, y], ...] as fractions of the panel width -> [(y, x)] in crop pixels."""
        v = v or []
        if not isinstance(v, list) or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in v) or len(v) < at_least:
            raise ValueError(f"{name} must be a list of [x, y] pairs" + (f", at least {at_least}" if at_least else ""))
        s = self.side()
        return [(min(max(float(y), 0.0), 1.0) * s, min(max(float(x), 0.0), 1.0) * s) for x, y in v]

    def edited(self, f, m, title, box=None, pos=(), neg=(), poly=None):
        """Frame f with the tracker's outlines and mask m (crop pixels) outlined in magenta, the prompt drawn on it, and
        the caption: m's area against a cell's and the tracker masks it covers."""
        canvas = self.panel(f)
        k = R.PANEL_SIZE / self.side()
        big = cv2.resize(m.astype(np.uint8), (R.PANEL_SIZE, R.PANEL_SIZE), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, cs, -1, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.drawContours(canvas, cs, -1, EDIT_COLOUR, 2, cv2.LINE_AA)
        if box is not None:
            y0, x0, y1, x1 = (int(round(v * k)) for v in box)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (235, 235, 235), 1, cv2.LINE_AA)
        if poly is not None:
            cv2.polylines(canvas, [np.array([(x * k, y * k) for y, x in poly], np.int32)], True, (235, 235, 235), 1, cv2.LINE_AA)
        for pts, colour, mark in ((pos, (90, 230, 90), cv2.MARKER_CROSS), (neg, (70, 70, 255), cv2.MARKER_TILTED_CROSS)):
            for y, x in pts:
                cv2.drawMarker(canvas, (int(x * k), int(y * k)), (0, 0, 0), mark, 16, 4)
                cv2.drawMarker(canvas, (int(x * k), int(y * k)), colour, mark, 16, 2)
        off = f - self.e["t"]
        img = np.vstack([R.header(canvas.shape[1], f"frame t{off:+d}, {title}"), canvas])
        self.result = {"frame": f, "mask": m}
        area = int(m.sum())
        if not area:
            return f"Frame t{off:+d}: {title} is empty.", img
        a = cfg.card().measured["cell_area_px"]
        seg = seg_of(self.e["crop"])(f)
        ids, n = np.unique(seg[m], return_counts=True)
        sizes = dict(zip(*np.unique(seg, return_counts=True)))
        parts = [f"{100 * c / area:.0f}% of it on {self.letter.get(int(l), 'an unlettered mask')} "
                 f"({100 * c / sizes[l]:.0f}% of that mask)" for l, c in sorted(zip(ids.tolist(), n.tolist()), key=lambda p: -p[1])
                 if l and c >= 0.05 * area]
        free = int(n[ids == 0].sum()) if (ids == 0).any() else 0
        if free >= 0.05 * area:
            parts.append(f"{100 * free / area:.0f}% on no mask")
        return (f"Frame t{off:+d}: {title} (magenta), {area} px (a single cell is about {a['p5']}-{a['p95']} px); "
                + "; ".join(parts) + "."), img

    def segment(self, args):
        f = self.off(args)
        b = args.get("box")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            raise ValueError("box must be [x0, y0, x1, y1] as fractions of the panel width")
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in b)
        if x1 - x0 < 0.01 or y1 - y0 < 0.01:
            raise ValueError("box is too small (corners as fractions of the panel width, x0 < x1, y0 < y1)")
        s = self.side()
        box = (y0 * s, x0 * s, y1 * s, x1 * s)
        pos, neg = self.points(args.get("points"), "points"), self.points(args.get("negatives"), "negatives")
        from .reseg import segment
        m, score = segment(self.crop_image(f), (str(cfg.card().path), f, tuple(self.e["crop"])), box, pos, neg)
        n = len(pos) + len(neg)
        return self.edited(f, m, "SAM2 mask from the box" + (f" and {n} point{'s' * (n > 1)}" if n else "")
                           + f", score {score:.2f}", box, pos, neg)

    def outline(self, args):
        f = self.off(args)
        poly = self.points(args.get("points"), "points", 3)
        s = self.side()
        m = np.zeros((s, s), np.uint8)
        cv2.fillPoly(m, [np.array([(x, y) for y, x in poly], np.int32)], 1)
        return self.edited(f, m.astype(bool), f"outline drawn with {len(poly)} corners", poly=poly)

    def zoom(self, args):
        f = self.off(args)
        box = [min(1.0, max(0.0, float(v))) for v in args["box"]]
        x0, y0, x1, y1 = box
        if x1 - x0 < 0.02 or y1 - y0 < 0.02:
            raise ValueError("box is too small (corners as fractions of the panel width, x0 < x1, y0 < y1)")
        cy0, cx0, cy1, cx1 = self.e["crop"]
        side = cy1 - cy0
        X0, X1 = cx0 + int(x0 * side), cx0 + int(np.ceil(x1 * side))
        Y0, Y1 = cy0 + int(y0 * side), cy0 + int(np.ceil(y1 * side))
        card = cfg.card()
        import tifffile
        raw = tifffile.imread(card.images_dir / f"t{f:03d}.tif")[Y0:Y1, X0:X1].astype(np.float32)
        lo, hi = np.percentile(raw, (1, 99.5))
        img = np.clip((raw - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        s = ZOOM_PX / max(img.shape)
        img = cv2.cvtColor(cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        if args.get("outlines"):
            seg = tifffile.imread(card.gt() / "SEG" / f"man_seg{f:03d}.tif")[Y0:Y1, X0:X1]
            seg = cv2.resize(seg.astype(np.int32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            for l in np.unique(seg[seg > 0]):
                cs, _ = cv2.findContours((seg == l).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(img, cs, -1, R.SOURCE_COLOUR, 1, cv2.LINE_AA)
                if int(l) in self.letter:
                    ys, xs = np.nonzero(seg == l)
                    cv2.putText(img, self.letter[int(l)], (int(xs.mean()) - 6, int(ys.mean()) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        off = f - self.e["t"]
        return (f"Frame t{off:+d}, box [{x0:.2f}, {y0:.2f}, {x1:.2f}, {y1:.2f}] at {s * side / R.PANEL_SIZE:.1f}x the panel's "
                f"scale, {'with' if args.get('outlines') else 'no'} outlines."), img

    def track(self, args):
        L = str(args.get("letter", "")).strip().upper()
        if L not in self.label:
            raise ValueError(f"unknown letter {L!r}; letters of this window: {', '.join(sorted(self.label, key=lambda s: (len(s), s)))}")
        lab, t = self.label[L], self.e["t"]
        card = cfg.card()
        ranges = _ranges()
        fs = _fs()
        if lab not in ranges:
            return f"Track {L} is a corrected label of this window and has no tracker history.", None
        b, e_ = ranges[lab]
        cy0, cx0, cy1, cx1 = self.e["crop"]
        side = cy1 - cy0
        H, W = card.measured["image_shape"]
        d = card.diameter
        pos = lambda f, i: fs[f][i][:2]
        def where(f, i):
            y, x = pos(f, i)
            edge = min(y, x, H - 1 - y, W - 1 - x) < 1.6 * d
            return f"({(x - cx0) / side:.2f},{(y - cy0) / side:.2f})" + (" at the image edge" if edge else "")
        def tag(i):
            return self.letter.get(i, f"#{i} (not in the window)")
        out = [f"Track {L}: first mask at t{b - t:+d} {where(b, lab)}, last mask at t{e_ - t:+d} {where(e_, lab)}, "
               f"{e_ - b + 1} frames."]
        for kind, f0, sign in (("ends", b, -1), ("starts", e_, +1)):
            y, x = pos(f0, lab)
            near = []
            for i, (bb, ee) in ranges.items():
                if i == lab:
                    continue
                f1 = ee if kind == "ends" else bb       # another track ending just before this one starts, or starting just after it ends
                if 0 <= sign * (f1 - f0) <= 8 and f1 in fs and i in fs[f1]:
                    yy, xx = pos(f1, i)
                    dist = np.hypot(yy - y, xx - x) / d
                    if dist <= 3:
                        near.append((abs(f1 - f0), dist, f"{tag(i)} {kind[:-1]}s at t{f1 - t:+d}, {dist:.1f} cell diameters away"))
            when = "before it starts" if kind == "ends" else "after it ends"
            out.append(f"Tracks that {kind[:-1]} within 8 frames {when}, within 3 cell diameters: "
                       + ("; ".join(s for *_, s in sorted(near)[:4]) if near else "none") + ".")
        return " ".join(out), None

    def run(self, name, args):
        try:
            if isinstance(args, str):
                args = json.loads(args or "{}")
            return {"look": self.look, "zoom": self.zoom, "track": self.track, "segment": self.segment,
                    "outline": self.outline}[name](args)
        except KeyError:
            return f"unknown tool {name!r}", None
        except Exception as ex:
            return f"{name} failed: {ex}", None


_cache = {}


def _ranges():
    k = ("ranges", cfg.card().path)
    if k not in _cache:
        _cache[k] = track_ranges()
    return _cache[k]


def _fs():
    card = cfg.card()
    k = ("fs", card.path)
    if k not in _cache:
        _cache[k] = frame_stats(card.data_dir, card.sequence, card.n_frames, card.workspace / "frame_stats_cache.json")
    return _cache[k]


def tools_text(e, nv):
    lo, hi = max(0, e["frames"][0] - LOOK_REACH), min(cfg.card().n_frames - 1, e["frames"][1] + LOOK_REACH)
    return TOOLS_TEXT.format(lo=lo - e["t"], hi=hi - e["t"], nv=nv)


def with_tools(text, e, nv):
    """The prompt of prompt.build with its no-tools line replaced by the tools paragraph."""
    for old in ("Every frame is already shown above.",):
        if old in text:
            return text.replace(old, tools_text(e, nv))
    raise ValueError("prompt has no tools line to replace")


def compact(ans):
    """A draft answer as the verify prompt shows it: cells, boxes and spurious masks, without notes."""
    ans = ans if isinstance(ans, dict) else {}
    cells = [{k: c[k] for k in ("masks", "boxes", "confidence") if k in c} for c in ans.get("cells") or [] if isinstance(c, dict)]
    spur = [{k: x[k] for k in ("mask", "frames", "confidence") if k in x} for x in ans.get("spurious") or [] if isinstance(x, dict)]
    return json.dumps({"cells": cells, "spurious": spur})


def with_verify(text, e, nv, draft):
    """The prompt of prompt.build with its no-tools line replaced by the draft and the tools paragraph (draft ->
    verify -> revise: the second call of a window)."""
    lo, hi = max(0, e["frames"][0] - LOOK_REACH), min(cfg.card().n_frames - 1, e["frames"][1] + LOOK_REACH)
    old = "Every frame is already shown above."
    if old not in text:
        raise ValueError("prompt has no tools line to replace")
    return text.replace(old, VERIFY_TEXT.format(draft=compact(draft), lo=lo - e["t"], hi=hi - e["t"], nv=nv))


def png_url(img):
    import base64
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def loop(client, model, text, images, win, max_calls=4, extra_body=None, temperature=0.0, top_p=1.0, max_tokens=6000,
         system=None, save_image=None, inline=False):
    """Ask, run the tool calls, return the transcript in ms-swift agent form plus usage.
    images: BGR arrays or PNG paths. save_image(img) -> path for tool images (training data). inline: images go
    inside the tool message (vLLM accepts that, and it is how the training rows render them); otherwise, as the
    OpenAI format wants, in a user turn after the tool messages.
    -> {"messages": [...], "tool_images": [...], "final": text, "usage": {...}, "cost": $, "calls": n}"""
    content = [{"type": "text", "text": text}]
    for im in images:
        url = png_url(cv2.imread(im) if isinstance(im, str) else im)
        content.append({"type": "image_url", "image_url": {"url": url}})
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    swift, tool_images, usage, cost, calls = [], [], {"in": 0, "out": 0, "cached": 0}, 0.0, 0
    final = ""
    for turn in range(max_calls + 1):
        req = dict(model=model, messages=msgs, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        if calls < max_calls:
            req["tools"] = TOOLS
        if extra_body:
            req["extra_body"] = extra_body
        r = client.chat.completions.create(**req)
        u = r.usage
        usage["in"] += u.prompt_tokens; usage["out"] += u.completion_tokens
        det = getattr(u, "prompt_tokens_details", None)
        usage["cached"] += int(getattr(det, "cached_tokens", 0) or 0) if det else 0
        c = getattr(u, "cost", None) or (getattr(u, "model_extra", None) or {}).get("cost")
        cost += float(c or 0)
        m = r.choices[0].message
        tcs = list(m.tool_calls or [])[: max_calls - calls]
        said = (m.content or "").strip()
        if not tcs:
            final = said
            swift.append({"role": "assistant", "content": said})
            break
        msgs.append({"role": "assistant", "content": m.content or "",
                     "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in tcs]})
        if said:
            swift.append({"role": "assistant", "content": said})
        pend = []
        for tc in tcs:
            calls += 1
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            note, img = win.run(tc.function.name, args)
            swift.append({"role": "tool_call", "content": json.dumps({"name": tc.function.name, "arguments": args})})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": note if img is None or not inline else
                         [{"type": "text", "text": note}, {"type": "image_url", "image_url": {"url": png_url(img)}}]})
            if img is not None:
                tool_images.append(save_image(img) if save_image else img)
                if not inline:
                    pend.append(img)
                swift.append({"role": "tool_response", "content": note + " <image>"})
            else:
                swift.append({"role": "tool_response", "content": note})
        if pend:  # a tool message carries text only: the images follow as a user turn
            msgs.append({"role": "user", "content": [{"type": "text", "text": "Images returned by the tool calls above, in order."}]
                         + [{"type": "image_url", "image_url": {"url": png_url(im)}} for im in pend]})
        if calls >= max_calls:
            msgs.append({"role": "user", "content": "No tool calls remain. Give the final JSON answer now."})
    return {"messages": swift, "tool_images": tool_images, "final": final, "usage": usage, "cost": round(cost, 5), "calls": calls}
