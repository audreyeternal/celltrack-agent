"""Command-line interface to the agentic tracking-repair harness for coding agents (skill: repair-tracking).
Each invocation runs one harness tool call and updates a CTC-format movie tracking folder in place:

  repair_cli.py init     --movie RESULT_DIR --card CARD.yaml
  repair_cli.py suspects --movie RESULT_DIR [--limit 40]
  repair_cli.py call     --movie RESULT_DIR TOOL 'JSON' [--focus 12,34] [--note why]
  repair_cli.py undo     --movie RESULT_DIR
  repair_cli.py log      --movie RESULT_DIR
  repair_cli.py close    --movie RESULT_DIR [--scope interior,border,gaps] [--remark ..]

RESULT_DIR layout:
  SEG/man_seg###.tif, TRA/man_track.txt   repaired tracking, rewritten at every apply_edit and undo
  original/SEG, original/TRA              snapshot of the tracking before repair (created once by init)
  refine/                                 session.json, edits.jsonl, calls.jsonl, notes.md, summary.json

Scratch workspace defaults to RESULT_DIR/refine/.work (or $REPAIR_WORK/<movie> if REPAIR_WORK is set)
and is removed on close (unless --keep-work is passed).
"""
import argparse, fcntl, json, os, pickle, shutil, sys, time
from pathlib import Path
import numpy as np, tifffile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from harness.config import Card
from harness.data import stats
from harness.agentic import sam, view as V
from harness.agentic.state import State, _man_track_parents
from harness.agentic.tools import Env

MAX_TILES = 16
TOOLS = ("zoom_in", "inspect_frames", "inspect_motion", "inspect_lineage", "run_sam", "apply_edit")


class LongEnv(Env):
    """Env subclass allowing run_sam to propagate beyond 8 frames per direction using SAM 2 video propagation."""
    max_propagate = 1000
    max_side = 512

    def t_run_sam(self, a):
        fw = max(0, int(a.get("propagate_forward") or 0))
        bw = max(0, int(a.get("propagate_backward") or 0))
        if fw <= 8 and bw <= 8:
            return super().t_run_sam(a)
        fw, bw = min(self.max_propagate, fw), min(self.max_propagate, bw)
        f = self._f(a)
        pts = a.get("points") or []
        lbl = a.get("point_labels") or [1] * len(pts)
        box = a.get("box")
        pos = [(float(x), float(y)) for (x, y), l in zip(pts, lbl) if int(l)]
        neg = [(float(x), float(y)) for (x, y), l in zip(pts, lbl) if not int(l)]
        if not pos and box is None:
            raise ValueError("give at least one point with label 1, or a box")
        if box is not None:
            bx = [min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])]
            cx, cy, ext = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, max(bx[2] - bx[0], bx[3] - bx[1])
        else:
            bx = None
            cx, cy, ext = float(np.mean([p[0] for p in pos])), float(np.mean([p[1] for p in pos])), self.d
        drift = self.step["median"] * max(fw, bw) + 6 * self.step["p99"]
        side = int(min(self.max_side, max(192, 2 * ext + 64, 2 * drift + 64)))
        x0, y0, x1, y1 = V.square(cx, cy, side, self.s.H, self.s.W)
        res = sam.request(self.card.images_dir, f, (y0, x0, y1, x1), bx, pos, neg, fw, bw, timeout=1200)
        frames, scores = {}, {}
        for g, (m, sc) in sorted(res.items()):
            if m.any():
                ys, xs = np.nonzero(m)
                frames[g] = (y0 + int(ys.min()), x0 + int(xs.min()), m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())
                scores[g] = sc
        if not frames:
            return "SAM2 returned an empty mask in every frame.", []
        name = self.s.add_temp(frames, scores)
        cell = self.card.measured["cell_area_px"]
        lost = [g for g in sorted(res) if g not in frames]
        notes, areas, prev = [], {}, None
        for g in sorted(frames):
            full = self.s.temp_mask(name, g)
            ar = int(full.sum())
            areas[g] = ar
            lab = self.s.labels(g)
            ids, n = np.unique(lab[full], return_counts=True)
            on = [(j, c) for j, c in zip(ids.tolist(), n.tolist()) if j and c >= 0.3 * ar]
            ys, xs = np.nonzero(full)
            why = []
            if on:
                why.append(", ".join(f"{100 * c / ar:.0f}% on track {j}" for j, c in on))
            if prev and not 0.6 < ar / prev < 1.7:
                why.append(f"area {prev} -> {ar} px")
            if why:
                notes.append(f"  frame {g}: {ar} px at ({xs.mean():.0f},{ys.mean():.0f}); " + "; ".join(why))
            prev = ar
        out = [f"Temporary mask {name} (magenta): prompt in frame {f}, followed {bw} frames back and {fw} forward on a "
               f"{side} px region. It has a mask in {len(frames)} of {len(res)} frames"
               + (f" (lost in {_ranges(lost)})" if lost else "") + f"; area {min(areas.values())}-{max(areas.values())} px "
               f"(a single cell here is about {cell['p5']}-{cell['p95']} px). Nothing is changed until apply_edit uses it."]
        out.append("Frames where it lies mostly on an existing track or its size jumps:" if notes else
                   "It lies on no existing track in any frame and its size changes smoothly.")
        out += notes[:40] + ([f"  ... and {len(notes) - 40} more"] if len(notes) > 40 else [])
        fs_ = sorted(frames)
        pick = sorted({f} | {fs_[round(k * (len(fs_) - 1) / (MAX_TILES - 1))] for k in range(MAX_TILES)} & set(fs_))
        tiles = [V.view(self.s, g, (x0, y0, x1, y1), 320, focus=self.focus, temps=[(name, self.s.temp_mask(name, g))],
                        title=f"frame {g}: {name}")[0] for g in pick]
        out.append(f"The picture shows {name} in frames {', '.join(map(str, pick))}.")
        return "\n".join(out), tiles


def _ranges(fr):
    out, a = [], None
    for k, g in enumerate(fr):
        if a is None:
            a = g
        if k == len(fr) - 1 or fr[k + 1] != g + 1:
            out.append(f"{a}" if a == g else f"{a}-{g}")
            a = None
    return ", ".join(out)


def _expand(edits):
    """Expand add_detection or replace_mask with start_frame/end_frame into per-frame edits."""
    out = []
    for e in edits:
        if e.get("operation") in ("add_detection", "replace_mask") and e.get("frame") is None and e.get("start_frame") is not None:
            for g in range(int(e["start_frame"]), int(e["end_frame"]) + 1):
                out.append({k: v for k, v in e.items() if k not in ("start_frame", "end_frame")} | {"frame": g})
        else:
            out.append(e)
    return out


def _default_work(movie_dir: Path) -> Path:
    env_work = os.environ.get("REPAIR_WORK", "").strip()
    if env_work:
        return Path(env_work).resolve() / movie_dir.name
    return movie_dir / "refine" / ".work"


def _meta(d):
    return json.loads((d / "refine" / "session.json").read_text())


def _save_meta(d, m):
    (d / "refine" / "session.json").write_text(json.dumps(m, indent=1))


def _work(m):
    w = Path(m["work"])
    if not (w / "fs.json").exists():
        sys.exit(f"work folder {w} is missing (session closed?): run init --resume to rebuild from SEG")
    return w


def _fs_of(seg, n):
    return {str(f): {str(i): [float(c[0]), float(c[1]), ar] for i, (c, ar) in stats(tifffile.imread(seg / f"man_seg{f:03d}.tif")).items()}
            for f in range(n)}


class ApartState(State):
    """State subclass that optionally permits merge_detections on separated pieces of an elongated cell (--allow-apart)."""
    APART = 3.5
    allow_apart = False

    def _pieces_touch(self, ids, f0, f1):
        if not self.allow_apart:
            return super()._pieces_touch(ids, f0, f1)
        own = self.card.measured
        self.card.measured = {**own, "diameter_px": 2 * self.APART * float(own["diameter_px"])}
        try:
            super()._pieces_touch(ids, f0, f1)
        finally:
            self.card.measured = own
        from scipy import ndimage
        for f in range(f0, f1 + 1):
            here = [i for i in ids if i in self.fs[f]]
            lab = self.labels(f) if len(here) > 1 else None
            for a, b in zip(here, here[1:]):
                self.apart.append([f, a, b, round(float(ndimage.distance_transform_edt(lab != a)[lab == b].min()))])


def _one_piece(s, edits):
    from scipy import ndimage
    from bridge import EIGHT, bridge
    extra, done, shut = [], {}, {}
    for e in edits:
        if e.get("operation") != "merge_detections":
            continue
        i = int(e["track_ids"][0])
        f0 = int(e["start_frame"] if e.get("start_frame") is not None else e["frame"])
        f1 = int(e["end_frame"]) if e.get("end_frame") is not None else f0
        for f in range(f0, f1 + 1):
            if i not in s.fs[f] or f in done.get(i, []):
                continue
            lab = s.labels(f)
            if ndimage.label(lab == i, EIGHT)[1] < 2:
                continue
            full = bridge(s.image(f), lab, i)
            if full is None:
                shut.setdefault(i, []).append(f)
                continue
            ys, xs = np.nonzero(full)
            y0, x0 = int(ys.min()), int(xs.min())
            name = s.add_temp({f: (y0, x0, full[y0:ys.max() + 1, x0:xs.max() + 1].copy())}, {f: 1.0})
            extra.append({"operation": "replace_mask", "frame": f, "track_id": i, "mask_id": name})
            done.setdefault(i, []).append(f)
    t = "".join(f"\nParts of track {i} joined into one mask in frames {_ranges(v)}: inspect the result." for i, v in done.items())
    t += "".join(f"\nTrack {i} stays in separate parts in frames {_ranges(v)}: another cell lies between them." for i, v in shut.items())
    return extra, t


def _no_specks(s, edits):
    from scipy import ndimage
    from bridge import EIGHT
    extra, done = [], {}
    for e in edits:
        i = int(e["track_id"])
        for f in range(int(e["start_frame"]), int(e["end_frame"]) + 1):
            if i not in s.fs[f]:
                continue
            l, n = ndimage.label(s.labels(f) == i, EIGHT)
            if n < 2:
                continue
            q = sorted((l == k for k in range(1, n + 1)), key=lambda m: -int(m.sum()))
            keep = q[0].copy()
            for m in q[1:]:
                if ndimage.binary_erosion(m, EIGHT).any():
                    keep |= m
            if keep.sum() == (l > 0).sum():
                continue
            ys, xs = np.nonzero(keep)
            y0, x0 = int(ys.min()), int(xs.min())
            name = s.add_temp({f: (y0, x0, keep[y0:ys.max() + 1, x0:xs.max() + 1].copy())}, {f: 1.0})
            extra.append({"operation": "replace_mask", "frame": f, "track_id": i, "mask_id": name})
            done.setdefault(i, []).append(f)
    return extra, "".join(f"\nSpecks removed from track {i} in frames {_ranges(v)}." for i, v in done.items())


def _part_to(s, jobs):
    from scipy import ndimage
    from bridge import EIGHT
    out, txt, nxt = [], [], s.next_id
    tmp = lambda f, m: (lambda ys, xs: s.add_temp({f: (int(ys.min()), int(xs.min()), m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())}, {f: 1.0}))(*np.nonzero(m))
    cur = {}
    lab_of = lambda f: cur[f] if f in cur else s.labels(f)
    n = len(s.fs)
    for e in jobs:
        i, to = int(e["track_id"]), e["to"]
        f0 = int(e["start_frame"] if e.get("start_frame") is not None else e["frame"])
        f1 = int(e["end_frame"]) if e.get("end_frame") is not None else f0
        new = None
        done = []
        for f in range(f0, f1 + 1):
            lab = lab_of(f)
            l, k = ndimage.label(lab == i, EIGHT)
            if k < 2:
                continue
            q = sorted((l == j for j in range(1, k + 1)), key=lambda m: -int(m.sum()))
            crumbs = [m for m in q[1:] if not ndimage.binary_erosion(m, EIGHT).any()]
            q = [q[0]] + [m for m in q[1:] if ndimage.binary_erosion(m, EIGHT).any()]
            if len(q) < 2 and to != "drop":
                continue
            if to == "drop":
                go = q[1:] or crumbs
            else:
                ref, other = (i, False) if to == "new" else (int(to), True)
                near = [g for d in range(n) for g in dict.fromkeys((f - d, f + d)) if 0 <= g < n and (d or other)]
                whole = lambda g: ref in s.fs[g] and (other or ndimage.label(lab_of(g) == ref, EIGHT)[1] == 1)
                g = next((g for g in near if whole(g)), None)
                if g is None:
                    sys.exit(f"part_to: track {ref} has no mask to compare with")
                away = ndimage.distance_transform_edt(lab_of(g) != ref)
                d = [float(away[m].mean()) for m in q]
                go = [q[int(np.argmin(d) if other else np.argmax(d))]]
            part = np.logical_or.reduce(go)
            keep = (lab == i) & ~np.logical_or.reduce([part, *crumbs])
            lab = np.where(lab == i, 0, lab)
            lab[keep] = i
            out.append({"operation": "replace_mask", "frame": f, "track_id": i, "mask_id": tmp(f, keep)})
            if to == "new":
                if new is None:
                    new, nxt = nxt, nxt + 1
                    out.append({"operation": "add_detection", "frame": f, "mask_id": tmp(f, part)})
                else:
                    out.append({"operation": "add_detection", "frame": f, "track_id": new, "mask_id": tmp(f, part)})
                lab[part] = new
            elif to != "drop":
                t = int(to)
                if (lab == t).any():
                    out.append({"operation": "replace_mask", "frame": f, "track_id": t, "mask_id": tmp(f, part | (lab == t))})
                else:
                    out.append({"operation": "add_detection", "frame": f, "track_id": t, "mask_id": tmp(f, part)})
                lab[part] = t
            cur[f] = lab
            done.append(f)
        txt.append(f"\nPart of track {i} in frames {_ranges(done) if done else 'none'} -> {new if to == 'new' else to}.")
    return out, "".join(txt)


def _state(d):
    m = _meta(d)
    w = _work(m)
    card = Card(m["card"])
    fs = {int(f): {int(i): v for i, v in x.items()} for f, x in json.loads((w / "fs.json").read_text()).items()}
    s = ApartState(card, live_dir=d / "SEG", fs=fs)
    if (w / "temp.pkl").exists():
        s.temp = pickle.loads((w / "temp.pkl").read_bytes())
    return s, m, w


def _save_fs(w, fs):
    (w / "fs.json").write_text(json.dumps({str(f): {str(i): v for i, v in x.items()} for f, x in fs.items()}))


def _load_parents(d):
    pj = d / "SEG" / "parents.json"
    if pj.exists():
        return {int(k): int(v) for k, v in json.loads(pj.read_text()).items()}
    return _man_track_parents(d / "TRA" / "man_track.txt")


def _write_tra(d, fs, parents=None):
    """Rewrite TRA/man_track.txt from the current SEG masks and parent links."""
    tr = {}
    for f in sorted(fs, key=int):
        for i in fs[f]:
            t = tr.setdefault(int(i), [int(f), int(f)])
            t[1] = int(f)
    if parents is None:
        parents = _load_parents(d)
    valid_p = {k: v for k, v in parents.items() if k in tr and v in tr and tr[v][1] < tr[k][0]}
    (d / "TRA").mkdir(exist_ok=True)
    tmp = d / "TRA" / ".man_track.txt"
    tmp.write_text("".join(f"{i} {a_} {b} {valid_p.get(i, 0)}\n" for i, (a_, b) in sorted(tr.items())))
    tmp.replace(d / "TRA" / "man_track.txt")
    return len(tr)


def _log_edit(d, row):
    with open(d / "refine" / "edits.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def init(a):
    d = Path(a.movie).resolve()
    card = Card(a.card)
    r = d / "refine"
    if (r / "session.json").exists() and not a.resume:
        sys.exit(f"{d} already has a repair session: pass --resume to continue")
    seg = d / "SEG"
    n = len(list(seg.glob("man_seg*.tif")))
    if n != card.n_frames:
        sys.exit(f"{seg} has {n} frames, card expects {card.n_frames}")
    keep = d / "original"
    if not keep.exists():
        tmp = d / ".original_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(seg, tmp / "SEG")
        if (d / "TRA").exists():
            shutil.copytree(d / "TRA", tmp / "TRA")
        tmp.rename(keep)
    if card.human.get("divides") and not (seg / "parents.json").exists():
        parents = _man_track_parents(d / "TRA" / "man_track.txt")
        (seg / "parents.json").write_text(json.dumps({str(k): v for k, v in sorted(parents.items())}))
    r.mkdir(exist_ok=True)
    w = Path(a.work).resolve() if a.work else _default_work(d)
    if w.exists():
        shutil.rmtree(w)
    (w / "history").mkdir(parents=True)
    _save_fs(w, _fs_of(seg, card.n_frames))
    m = _meta(d) if a.resume else {
        "card": str(Path(a.card).resolve()),
        "n_obs": 0,
        "versions": 0,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    m["work"] = str(w)
    m["undo_from"] = m["versions"]
    _save_meta(d, m)
    print(f"{d}: {card.n_frames} frames; backup in {keep}; work folder {w}; session version {m['versions']}")


def call(a):
    d = Path(a.movie).resolve()
    s, m, w = _state(d)
    s.allow_apart = a.allow_apart
    s.apart = []
    focus = [int(x) for x in a.focus.split(",")] if a.focus else []
    if a.tool not in TOOLS:
        sys.exit(f"unknown tool {a.tool}; tools: {', '.join(TOOLS)}")
    args = json.loads(a.args)
    if a.tool == "apply_edit" and any(e.get("operation") == "undo" for e in (args.get("edits") or [])):
        sys.exit("use 'repair_cli.py undo --movie DIR' to undo an edit")
    case = {"focus": focus, "crop": [0, 0, s.H, s.W]}
    env = LongEnv(case, s, w, mode="agent", max_calls=10 ** 9, version=2)
    if a.tool == "apply_edit" and isinstance(args.get("edits"), list):
        args["edits"] = _expand(args["edits"])
    env.n_obs = m["n_obs"]
    joined = ""
    if a.tool == "apply_edit" and any(e.get("operation") == "join_parts" for e in args["edits"]):
        jobs = [e for e in args["edits"] if e.get("operation") == "join_parts"]
        new, joined = _one_piece(s, [{**e, "operation": "merge_detections", "track_ids": [e["track_id"]]} for e in jobs])
        args["edits"] = [e for e in args["edits"] if e.get("operation") != "join_parts"] + new
        if not args["edits"]:
            sys.exit("nothing to join: every mask in these frames is already a single component" + joined)
    if a.tool == "apply_edit" and any(e.get("operation") == "drop_specks" for e in args["edits"]):
        new, t = _no_specks(s, [e for e in args["edits"] if e.get("operation") == "drop_specks"])
        args["edits"] = [e for e in args["edits"] if e.get("operation") != "drop_specks"] + new
        joined += t
        if not args["edits"]:
            sys.exit("nothing to do: no specks in these masks" + joined)
    if a.tool == "apply_edit" and any(e.get("operation") == "part_to" for e in args["edits"]):
        new, t = _part_to(s, [e for e in args["edits"] if e.get("operation") == "part_to"])
        args["edits"] = [e for e in args["edits"] if e.get("operation") != "part_to"] + new
        joined += t
        if not args["edits"]:
            sys.exit("nothing to do: no mask in multiple parts there" + joined)
    text, imgs = env.call(a.tool, args)
    text += joined
    m["n_obs"] = env.n_obs
    ok = env.log[-1]["status"] == "ok"
    if a.tool == "apply_edit" and ok:
        extra, note = _one_piece(s, args["edits"])
        if extra:
            t2, _ = env.call("apply_edit", {"edits": extra})
            ok2 = env.log[-1]["status"] == "ok"
            note += "" if ok2 else "\nThe parts could not be joined: " + t2
            args["edits"] = args["edits"] + (extra if ok2 else [])
            m["n_obs"] = env.n_obs
        text += note
    if a.tool == "apply_edit" and ok:
        frames = s.changed_frames()
        v = m["versions"] + 1
        h = w / "history" / f"v{v:03d}"
        h.mkdir(parents=True)
        for f in frames:
            p = d / "SEG" / f"man_seg{f:03d}.tif"
            shutil.copy2(p, h / p.name)
        if (d / "SEG" / "parents.json").exists():
            shutil.copy2(d / "SEG" / "parents.json", h / "parents.json")
        s.bake()
        m["versions"] = v
        _save_fs(w, s.fs)
        nt = _write_tra(d, json.loads((w / "fs.json").read_text()), s.parent if s.divides else {})
        _log_edit(d, {"version": v, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "edits": args.get("edits"),
                      "focus": focus, "note": a.note, "frames": frames, "result": text, "tracks": nt}
                  | ({"apart_px": s.apart} if s.apart else {}))
        if s.apart:
            text += "\nJoined pieces, px between nearest pixels: " + ", ".join(f"{x[3]} in frame {x[0]}" for x in s.apart)
        text += f"\nSaved as session version {v} ({len(frames)} frames of SEG written, {nt} tracks)."
    if a.tool == "run_sam" and ok:
        (w / "temp.pkl").write_bytes(pickle.dumps(s.temp))
    _save_meta(d, m)
    with open(d / "refine" / "calls.jsonl", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": a.tool, "args": args, "focus": focus,
                             "note": a.note, "status": "ok" if ok else env.log[-1]["status"], "text": text}) + "\n")
    print(text)
    if len(imgs) > 1 and a.sheet:
        import cv2
        tiles = [cv2.imread(p) for p in imgs]
        q = Path(imgs[0]).with_name(Path(imgs[0]).stem.rsplit("_", 1)[0] + "_sheet.jpg")
        cv2.imwrite(str(q), V.sheet(tiles, cols=a.sheet), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("SHEET", q)
    else:
        for p in imgs:
            print("IMAGE", p)


def undo(a):
    d = Path(a.movie).resolve()
    m = _meta(d)
    w = _work(m)
    v = m["versions"]
    h = w / "history" / f"v{v:03d}"
    if not v or not h.exists():
        sys.exit("nothing to undo" if not v else f"version {v} predates the current work folder: cannot undo")
    fs = json.loads((w / "fs.json").read_text())
    for p in sorted(h.glob("man_seg*.tif")):
        shutil.copy2(p, d / "SEG" / p.name)
        fs[str(int(p.stem[7:]))] = {str(i): [float(c[0]), float(c[1]), ar] for i, (c, ar) in stats(tifffile.imread(p)).items()}
    if (h / "parents.json").exists():
        shutil.copy2(h / "parents.json", d / "SEG" / "parents.json")
    (w / "fs.json").write_text(json.dumps(fs))
    nt = _write_tra(d, fs)
    shutil.rmtree(h)
    m["versions"] = v - 1
    _save_meta(d, m)
    _log_edit(d, {"undo": v, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tracks": nt})
    print(f"undone version {v}; now at version {v - 1} ({nt} tracks)")


def tracks_of(fs):
    tr = {}
    for f in sorted(fs, key=int):
        for i, v in fs[f].items():
            tr.setdefault(int(i), []).append((int(f), v[1], v[0], v[2]))
    return tr


def suspects(a):
    d = Path(a.movie).resolve()
    m = _meta(d)
    card = Card(m["card"])
    H, W = card.measured["image_shape"]
    n, dia = card.n_frames, card.diameter
    tr = tracks_of(json.loads((_work(m) / "fs.json").read_text()))
    edge = lambda x, y: min(x, y, W - 1 - x, H - 1 - y)
    ends = {i: t[-1] for i, t in tr.items() if t[-1][0] < n - 1}
    starts = {i: t[0] for i, t in tr.items() if t[0][0] > 0}
    rows = []
    for i, (f, x, y, _) in ends.items():
        if edge(x, y) < a.border * dia:
            continue
        best = min(((abs(s[1] - x) + abs(s[2] - y), j, s[0]) for j, s in starts.items()
                    if j != i and 0 < s[0] - f <= a.gap and np.hypot(s[1] - x, s[2] - y) < a.radius * dia), default=None)
        rows.append(("end", i, f, x, y, len(tr[i]), best))
    for j, (f, x, y, _) in starts.items():
        if edge(x, y) < a.border * dia:
            continue
        best = min(((abs(e[1] - x) + abs(e[2] - y), i, e[0]) for i, e in ends.items()
                    if i != j and 0 < f - e[0] <= a.gap and np.hypot(e[1] - x, e[2] - y) < a.radius * dia), default=None)
        rows.append(("start", j, f, x, y, len(tr[j]), best))
    print(f"{len(tr)} tracks; ends before the last frame {len(ends)}, starts after frame 0 {len(starts)}; "
          f"inside the field (over {a.border} diameters from the border): listed below")
    for kind, i, f, x, y, ln, best in sorted(rows, key=lambda r: (r[5], r[2]))[:a.limit]:
        b = f"; nearest {'start' if kind == 'end' else 'end'}: track {best[1]} at frame {best[2]}" if best else ""
        print(f"{kind:5s} track {i:5d} at frame {f:3d} ({x:.0f},{y:.0f}), {ln} frames long{b}")
    gaps = [(i, [t[k][0] + 1 for k in range(len(t) - 1) if t[k + 1][0] - t[k][0] > 1]) for i, t in tr.items()]
    gaps = [(i, g) for i, g in gaps if g]
    print(f"tracks with frames missing inside their life: {len(gaps)}" + (": " + ", ".join(f"{i} (from {g[0]})" for i, g in gaps[:20]) if gaps else ""))


def _summary(tra, n):
    if not tra.exists():
        return {}
    rows = [list(map(int, l.split())) for l in tra.read_text().split("\n") if l.strip()]
    ln = [b - a_ + 1 for _, a_, b, _ in rows]
    return {"tracks": len(rows), "full_length": sum(1 for _, a_, b, _ in rows if a_ == 0 and b == n - 1),
            "short_1_2_frames": sum(1 for x in ln if x <= 2), "median_length": float(np.median(ln)) if ln else 0.0,
            "starts_after_first_frame": sum(1 for _, a_, _, _ in rows if a_ > 0),
            "ends_before_last_frame": sum(1 for _, _, b, _ in rows if b < n - 1)}


def close(a):
    d = Path(a.movie).resolve()
    m = _meta(d)
    card = Card(m["card"])
    fs = _fs_of(d / "SEG", card.n_frames)
    nt = _write_tra(d, fs)
    tr = tracks_of(fs)
    gaps = sum(1 for t in tr.values() for x, y in zip(t, t[1:]) if y[0] - x[0] > 1)
    with_gaps = sum(1 for t in tr.values() if any(y[0] - x[0] > 1 for x, y in zip(t, t[1:])))
    edits = [json.loads(l) for l in (d / "refine" / "edits.jsonl").read_text().splitlines()] if (d / "refine" / "edits.jsonl").exists() else []
    out = {"started": m["created"], "closed": time.strftime("%Y-%m-%d %H:%M"), "session_version": m["versions"],
           "apply_edits": sum(1 for e in edits if "version" in e), "undos": sum(1 for e in edits if "undo" in e),
           "tool_calls": m["n_obs"], "tracks_with_gaps": with_gaps, "gaps": gaps,
           "original": _summary(d / "original" / "TRA" / "man_track.txt", card.n_frames),
           "refined": _summary(d / "TRA" / "man_track.txt", card.n_frames)}
    sp = d / "refine" / "summary.json"
    old = json.loads(sp.read_text()) if sp.exists() else {}
    if old.get("started"):
        out["started"] = old["started"]
    out["scope"] = [x for x in a.scope.split(",") if x] if a.scope is not None else old.get("scope", [])
    out["remark"] = a.remark if a.remark is not None else old.get("remark", "")
    sp.write_text(json.dumps(out, indent=1))
    w = Path(m["work"])
    if not a.keep_work and w.exists():
        shutil.rmtree(w)
    print(json.dumps(out, indent=1))
    print(f"{nt} tracks in {d}/TRA; work folder {w} {'kept' if a.keep_work else 'removed'}")


def show_log(a):
    d = Path(a.movie).resolve()
    for l in (d / "refine" / "edits.jsonl").read_text().splitlines():
        e = json.loads(l)
        print(f"undo of v{e['undo']:03d}" if "undo" in e else f"v{e['version']:03d}: {json.dumps(e['edits'])}  note: {e.get('note') or ''}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    mv = lambda q: q.add_argument("--movie", "--session", dest="movie", required=True, help="CTC movie result folder")
    q = sub.add_parser("init"); mv(q); q.add_argument("--card", required=True); q.add_argument("--work", default="")
    q.add_argument("--resume", action="store_true"); q.set_defaults(fn=init)
    q = sub.add_parser("call"); mv(q); q.add_argument("tool"); q.add_argument("args", nargs="?", default="{}")
    q.add_argument("--focus", default=""); q.add_argument("--note", default="", help="reason stored with an edit")
    q.add_argument("--sheet", type=int, default=4, help="tile multiple images into one sheet with N columns (0: individual images)")
    q.add_argument("--allow-apart", action="store_true", help="allow merge_detections on separated pieces of one cell")
    q.set_defaults(fn=call)
    q = sub.add_parser("undo"); mv(q); q.set_defaults(fn=undo)
    q = sub.add_parser("suspects"); mv(q); q.add_argument("--limit", type=int, default=40)
    q.add_argument("--border", type=float, default=1.5, help="exclude ends/starts nearer the border than this many diameters")
    q.add_argument("--gap", type=int, default=30); q.add_argument("--radius", type=float, default=4.0); q.set_defaults(fn=suspects)
    q = sub.add_parser("close"); mv(q); q.add_argument("--keep-work", action="store_true")
    q.add_argument("--scope", default=None, help="comma-separated repair scope, e.g. interior,border,gaps")
    q.add_argument("--remark", default=None, help="one-line summary note")
    q.set_defaults(fn=close)
    q = sub.add_parser("log"); mv(q); q.set_defaults(fn=show_log)
    a = p.parse_args()
    if a.cmd in ("init", "call", "undo", "close"):
        lock_dir = Path(a.movie).resolve() / "refine"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock = open(lock_dir / ".lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
    a.fn(a)


if __name__ == "__main__":
    main()
