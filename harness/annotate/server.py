"""Annotation server for human tool-use trajectories (L0).

The page is the agent's environment and the person is its policy: what the page shows of a window is exactly what
the model is given (the training row's prompt and images), and anything more costs a tool call that the model could
make the same way (harness.agent.Window: look, zoom, track, segment, outline), rendered by the same code. Every call
is stored with its arguments, the image and caption it returned, and the thought typed since the call before. The
reference stays hidden until the answer is submitted; then the page shows the reward (harness.rl.reward), the
reference answer and the reference outlines. One JSON file per window, written after every change:

  <out>/<well>__<event>.json   {"item", "status", "calls", "views", "answer", "thought", "reveal", ...}
  <out>/obs/<well>__<event>/<n>.png   the image of call n

Two things on the page are not model actions and are recorded as such: assigning tokens, boxes and outlines to the
answer, and "snap" (an outline replaced by the reference mask it overlaps most: the decision to redraw is the
person's, the pixels the reference's; stored with source "reference").

  python scripts/train/annotate.py serve --queue <queue.jsonl> --out <dir> [--port 8765] [--sam-device cuda:0]
"""
import json, re, threading, time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2, numpy as np, tifffile

from .. import config as cfg
from .. import render as R
from ..agent import Window, LOOK_REACH
from ..data import seg_of
from ..prompt import context_frames, meta_of

PAGE = Path(__file__).with_name("page.html")
TOOL_NAMES = ("look", "zoom", "track", "segment", "outline")
LOCK = threading.RLock()    # the harness keeps the active card in a global: one window at a time


def now():
    return datetime.now().isoformat(timespec="seconds")


def png(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def polygon(m, side, eps=0.6):
    """Largest outline of a bool crop mask -> [[x, y], ...] as fractions of the panel width."""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return []
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), eps, True)[:, 0]
    return [[round(float(x + 0.5) / side, 4), round(float(y + 0.5) / side, 4)] for x, y in c]


def fill(poly, side):
    m = np.zeros((side, side), np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(m, [np.array([(x * side, y * side) for x, y in poly], np.int32)], 1)
    return m.astype(bool)


class Item:
    """One queued window: its training row (prompt, images, reference answer) and the harness Window for tools."""

    def __init__(self, i, well, row, policy, out):
        self.i, self.well, self.row, self.policy = i, well, row, policy
        self.key = f"{well}__{row['event_id']}"
        self.path, self.obs = out / f"{self.key}.json", out / "obs" / self.key
        self.letter = json.loads(row["letter"]) if isinstance(row["letter"], str) else row["letter"]
        self.label = {v: int(k) for k, v in self.letter.items()}
        self.letters = sorted(self.label, key=lambda s: (len(s), s))
        self.t = row["t"]
        self.frames = list(range(row["frames"][0], row["frames"][1] + 1))
        self.state = json.loads(self.path.read_text()) if self.path.exists() else None
        self._win = None

    def use(self):
        """Make this window's card active (under LOCK) and return its Window."""
        if str(cfg.card().path) != str(cfg.ROOT / self.row["card"]) or str(cfg.policy().path) != str(self.policy):
            cfg.use(cfg.ROOT / self.row["card"], self.policy)
            self._win = None
        if self._win is None:
            e = {"id": self.row["event_id"], "t": self.t, "frames": self.row["frames"], "crop": self.row["crop"],
                 "focus": [self.label[l] for l in self.row["focus_letters"] if l in self.label]}
            self._win = Window(e, self.letter)
        return self._win

    def fresh(self):
        return {"item": {"well": self.well, "event_id": self.row["event_id"], "card": self.row["card"], "t": self.t,
                         "frames": self.row["frames"], "crop": self.row["crop"], "focus_letters": self.row["focus_letters"],
                         "policy": str(Path(self.policy).relative_to(cfg.ROOT)) if Path(self.policy).is_absolute() else str(self.policy)},
                "status": "open", "started": now(), "active_s": 0, "calls": [], "views": [], "snaps": [],
                "answer": {"cells": [], "spurious": [], "reason": ""}, "thought": "", "reveal": None, "comment": ""}

    def save(self):
        self.state["saved"] = now()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.path)

    def shown(self):
        """The images of the prompt: window frames and look-only frames, in time order (prompt.build's order)."""
        with LOCK:
            self.use()
            context = context_frames(self.frames)
        fs = sorted(self.frames + context)
        if len(fs) != len(self.row["images"]):
            raise RuntimeError(f"{self.key}: {len(self.row['images'])} images but {len(fs)} frames under {self.policy}")
        return [{"off": f - self.t, "kind": "context" if f in context else "window", "img": f"/api/img/{self.i}/{k}"}
                for k, f in enumerate(fs)]

    def info(self):
        with LOCK:
            win = self.use()
            seg = seg_of(self.row["crop"])
            presence = {}
            for f in self.frames:
                for l in np.unique(seg(f)).tolist():
                    if l and l in self.letter_int():
                        presence.setdefault(self.letter_int()[l], []).append(f - self.t)
            card = cfg.card()
            look = [win.lo - self.t, win.hi - self.t]
        text = self.row["messages"][0]["content"].replace("<image>", "")
        flag = next((p for p in text.split("\n\n") if p.startswith("An automatic screen") or p.startswith("This window continues")), "")
        table = text.split("Masks per track")[1].split("\n\n")[0].split("\n", 1)[1] if "Masks per track" in text else ""
        a = card.measured["cell_area_px"]
        side = self.row["crop"][2] - self.row["crop"][0]
        return {"i": self.i, "key": self.key, "well": self.well, "event_id": self.row["event_id"], "t": self.t,
                "window": [f - self.t for f in self.frames], "look": look, "shown": self.shown(),
                "letters": self.letters, "focus": self.row["focus_letters"], "presence": presence,
                "flag": flag, "table": table, "prompt": text, "cell_px": [a["p5"], a["p95"]], "crop_px": side,
                "step": card.measured["step_px"], "state": self.state or self.fresh()}

    def letter_int(self):
        return {int(k): v for k, v in self.letter.items()}

    def labels_png(self, off):
        """Tracker masks of frame t+off at panel resolution, each pixel the 1-based index of its letter (0: none)."""
        with LOCK:
            win = self.use()
            f = self.t + off
            if not 0 <= f < cfg.card().n_frames:
                raise ValueError("no such frame")
            _, mask = R.load_frame(win.meta, f)
        lut = {l: k + 1 for k, l in enumerate(self.letters)}
        out = np.zeros(mask.shape, np.uint8)
        for l in np.unique(mask).tolist():
            if l and l in self.letter_int():
                out[mask == l] = lut[self.letter_int()[l]]
        return png(out)

    def reference_png(self, off):
        """Outlines of the reference masks of frame t+off, RGBA at panel resolution (only after submitting)."""
        with LOCK:
            self.use()
            card = cfg.card()
            y0, x0, y1, x1 = self.row["crop"]
            ref = tifffile.imread(card.gt(card.reference) / "SEG" / f"man_seg{self.t + off:03d}.tif")[y0:y1, x0:x1]
        big = cv2.resize(ref.astype(np.int32), (R.PANEL_SIZE, R.PANEL_SIZE), interpolation=cv2.INTER_NEAREST)
        out = np.zeros((R.PANEL_SIZE, R.PANEL_SIZE, 4), np.uint8)
        for l in np.unique(big).tolist():
            if l:
                cs, _ = cv2.findContours((big == l).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(out, cs, -1, (0, 0, 0, 255), 4, cv2.LINE_AA)
                cv2.drawContours(out, cs, -1, (120, 255, 120, 255), 2, cv2.LINE_AA)
        return png(out)

    def tool(self, name, args, thought):
        if name not in TOOL_NAMES:
            raise ValueError(f"unknown tool {name}")
        with LOCK:
            win = self.use()
            win.result = None
            t0 = time.time()
            caption, img = win.run(name, args)
            dt = time.time() - t0
            res = win.result
        n = len(self.state["calls"])
        rec = {"n": n, "name": name, "args": args, "thought": thought, "caption": caption, "image": None,
               "outline": None, "retracted": False, "at": now(), "secs": round(dt, 2)}
        if img is not None:
            self.obs.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.obs / f"{n:02d}.png"), img)
            rec["image"] = f"obs/{self.key}/{n:02d}.png"
        if res is not None and res["mask"].any():
            rec["outline"] = polygon(res["mask"], self.row["crop"][2] - self.row["crop"][0])
        self.state["calls"].append(rec)
        self.state["thought"] = ""
        self.save()
        return rec

    def snap(self, off, poly):
        """The reference mask the outline overlaps most in frame t+off -> its outline (fractions), and a log entry."""
        if len(poly or []) < 3:
            raise ValueError("no outline to snap")
        with LOCK:
            self.use()
            card = cfg.card()
            y0, x0, y1, x1 = self.row["crop"]
            ref = tifffile.imread(card.gt(card.reference) / "SEG" / f"man_seg{self.t + off:03d}.tif")[y0:y1, x0:x1]
        side = y1 - y0
        m = fill(poly, side)
        ids, n = np.unique(ref[m], return_counts=True)
        best = [(c, l) for l, c in zip(ids.tolist(), n.tolist()) if l]
        if not best:
            return None
        c, l = max(best)
        r = ref == l
        out = polygon(r, side)
        iou = float((m & r).sum() / max((m | r).sum(), 1))
        self.state["snaps"].append({"offset": off, "drawn": poly, "reference": out, "iou": round(iou, 3), "at": now()})
        self.save()
        return {"outline": out, "iou": round(iou, 3)}

    def submit(self, answer):
        from ..rl.reward import reward
        ref = json.loads(self.row["messages"][-1]["content"])
        clean = {"cells": [{k: c[k] for k in ("masks", "boxes", "confidence", "note") if k in c} for c in answer.get("cells", [])],
                 "spurious": answer.get("spurious", []), "reason": answer.get("reason", "")}
        with LOCK:
            self.use()
            r, inf = reward(json.dumps(clean), dict(self.row, card=str(cfg.ROOT / self.row["card"])))
        mine = {" ".join(c["masks"].split()) for c in clean["cells"]}
        theirs = {" ".join(c["masks"].split()) for c in ref.get("cells", [])}
        sp = lambda a: {(s.get("mask"), tuple(sorted(int(x) for x in s.get("frames", [])))) for s in a.get("spurious", [])}
        self.state["reveal"] = {"reward": r, "info": inf, "reference": ref, "at": now(),
                                "cells_exact": sorted(mine & theirs), "cells_missing": sorted(theirs - mine),
                                "cells_extra": sorted(mine - theirs), "spurious_exact": sp(clean) == sp(ref)}
        self.state["status"] = "submitted"
        self.save()
        return self.state["reveal"]


class App:
    def __init__(self, queue, out, policy):
        self.out = Path(out)
        (self.out / "obs").mkdir(parents=True, exist_ok=True)
        rows = {}
        self.items = []
        for line in Path(queue).read_text().splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            src = Path(q.get("rows") or cfg.ROOT / "work" / "train" / "teach_chain_ce10" / q["well"] / "train.jsonl")
            if src not in rows:
                rows[src] = {r["event_id"]: r for r in map(json.loads, src.read_text().splitlines()) if r["step"] == 0}
            self.items.append(Item(len(self.items), q["well"], rows[src][q["event_id"]], policy, self.out))

    def queue(self):
        return [{"i": it.i, "key": it.key, "status": (it.state or {}).get("status", "new"),
                 "reward": ((it.state or {}).get("reveal") or {}).get("reward"),
                 "calls": len([c for c in (it.state or {}).get("calls", []) if not c["retracted"]])} for it in self.items]

    def item(self, i):
        it = self.items[i]
        if it.state is None:
            it.state = it.fresh()
            it.save()
        return it


def handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if ctype == "application/json" else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def fail(self, ex, code=400):
            self.send({"error": f"{type(ex).__name__}: {ex}"}, code=code)

        def do_GET(self):
            p = urlparse(self.path).path.strip("/").split("/")
            try:
                if p == [""]:
                    return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
                if p[:2] == ["api", "queue"]:
                    return self.send({"items": app.queue(), "out": str(app.out)})
                if p[:2] == ["api", "item"]:
                    warm(app, int(p[2]))
                    return self.send(app.item(int(p[2])).info())
                if p[:2] == ["api", "img"]:
                    return self.send(Path(app.items[int(p[2])].row["images"][int(p[3])]).read_bytes(), "image/png")
                if p[:2] == ["api", "obs"]:
                    f = (app.out / "obs" / p[2] / p[3]).resolve()
                    if app.out.resolve() not in f.parents:
                        raise PermissionError(p[3])
                    return self.send(f.read_bytes(), "image/png")
                if p[:2] == ["api", "labels"]:
                    return self.send(app.items[int(p[2])].labels_png(int(p[3])), "image/png")
                if p[:2] == ["api", "ref"]:
                    it = app.item(int(p[2]))
                    if it.state["status"] != "submitted":
                        raise PermissionError("the reference is shown after submitting")
                    return self.send(it.reference_png(int(p[3])), "image/png")
                self.send({"error": "not found"}, code=404)
            except Exception as ex:
                self.fail(ex)

        def do_POST(self):
            p = urlparse(self.path).path.strip("/").split("/")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                it = app.item(int(body["i"]))
                if p[:2] == ["api", "tool"]:
                    if it.state["status"] != "open":
                        raise PermissionError("this window is already submitted")
                    return self.send(it.tool(body["name"], body.get("args") or {}, body.get("thought", "")))
                if p[:2] == ["api", "save"]:   # everything but calls: those the server records itself
                    s = body["state"]
                    for k in ("answer", "thought", "views", "active_s", "comment", "ref_doubt"):
                        if k in s and (it.state["status"] == "open" or k in ("comment", "ref_doubt", "active_s")):
                            it.state[k] = s[k]
                    it.save()
                    return self.send({"ok": True, "saved": it.state["saved"]})
                if p[:2] == ["api", "retract"]:
                    c = it.state["calls"][int(body["n"])]
                    c["retracted"] = not c["retracted"]
                    it.save()
                    return self.send(c)
                if p[:2] == ["api", "snap"]:
                    return self.send(it.snap(int(body["offset"]), body["outline"]) or {"outline": None})
                if p[:2] == ["api", "submit"]:
                    if it.state["status"] == "submitted":
                        return self.send(it.state["reveal"])
                    it.state["answer"] = body["answer"]
                    it.state["thought"] = body.get("thought", "")
                    it.state["active_s"] = body.get("active_s", it.state["active_s"])
                    return self.send(it.submit(body["answer"]))
                if p[:2] == ["api", "skip"]:
                    it.state["status"] = "skipped" if it.state["status"] == "open" else "open"
                    it.state["comment"] = body.get("comment", it.state.get("comment", ""))
                    it.save()
                    return self.send({"status": it.state["status"]})
                self.send({"error": "not found"}, code=404)
            except Exception as ex:
                self.fail(ex)

    return H


def warm(app, i):
    """Load SAM2 and embed the window's frames in the background, so the first segment() answers at once."""
    def run():
        try:
            from .. import reseg
            it = app.items[i]
            with LOCK:
                win = it.use()
                reseg.image_predictor()
            for f in it.frames:
                with LOCK:
                    win = it.use()
                    key = (str(cfg.card().path), f, tuple(win.e["crop"]))
                    if key not in reseg._emb:
                        reseg.segment(win.crop_image(f), key, (0, 0, 4, 4))
        except Exception as ex:
            print("warm-up failed:", ex)
    threading.Thread(target=run, daemon=True).start()


def serve(queue, out, policy, port=8765, host="127.0.0.1"):
    app = App(queue, out, policy)
    first = next((it.i for it in app.items if (it.state or {}).get("status", "new") in ("new", "open")), 0)
    warm(app, first)
    srv = ThreadingHTTPServer((host, port), handler(app))
    print(f"{len(app.items)} windows, trajectories in {app.out}\nopen http://{host}:{port}/ (forward the port to your machine)", flush=True)
    srv.serve_forever()
