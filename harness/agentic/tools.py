"""The tools of the agentic harness and one episode's bookkeeping.

Six tools fetch evidence and test hypotheses, two change the state or end the episode:
  zoom_in          a region of one frame at high magnification, with or without outlines
  inspect_frames   a region over several frames, fixed in place or following a track
  inspect_motion   positions, steps and areas of tracks as numbers, with a plot of the trajectories
  inspect_lineage  a track's life: start, end, missing frames, what ends or starts next to its ends
  find_candidates  tracks that could continue a track (or precede it), and neighbours that could have swallowed it
  run_sam          SAM2 on a prompt, optionally followed through neighbouring frames: temporary masks
  apply_edit       typed edits of the tracking, committed as one transaction
  finish           end: corrected, no_error or unresolved

Every result starts with an envelope line: [obs_07 | tool | tracking v2 | ok]. A failed call says what to change.

On a card whose cells divide (2026-11-26) apply_edit also takes set_parent and clear_parent, a track's life names
its mother and daughters, and a daughter's label in the pictures carries her mother's number (155<92). None of that
is offered, shown or mentioned on a card whose cells do not divide.
"""
import json
from pathlib import Path
import cv2, numpy as np

from . import sam, view as V
from .state import EditError

MAX_FRAMES = 8            # frames per inspect_frames call
OPS = ("link_tracks", "unlink", "swap_identities", "delete_detection", "add_detection", "replace_mask",
       "merge_detections", "split_detection", "undo")


def _fn(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": props, "required": required}}}


_INT = lambda d: {"type": "integer", "description": d}
_NUM = lambda d: {"type": "number", "description": d}
_BOOL = lambda d: {"type": "boolean", "description": d}
_XY = lambda d: {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": d}
_BOX = lambda d: {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": d}

EVIDENCE = [
    _fn("zoom_in",
        "One frame, one region, enlarged from the microscope's own pixels (not from an earlier picture). For small or "
        "crowded cells, contact between cells, an outline that may hide a second cell, a faint cell without a mask. "
        "Returns the picture and the detections in view.",
        {"frame": _INT("frame number"), "bbox": _BOX("[x0, y0, x1, y1] in image pixels; at least 24 px a side"),
         "show_masks": _BOOL("draw the current tracking's outlines and track numbers (default true); false shows the raw image")},
        ["frame", "bbox"]),
    _fn("inspect_frames",
        f"A region in several frames (at most {MAX_FRAMES} per call; choose stride or call again for more): what happened before "
        "and after. The region is a square of roi_size px, either fixed in place (centred on `center`, or on where "
        "`track_id` is in the middle of the range) so that movement, neighbours and cells entering or leaving show, or, "
        "with follow_track, re-centred on the track in every frame so that its shape can be compared (in frames where "
        "the track has no mask the region stays at its nearest known position). Returns one picture per frame.",
        {"start_frame": _INT("first frame"), "end_frame": _INT("last frame"),
         "stride": _INT("take every stride-th frame (default 1)"),
         "track_id": _INT("track to centre on; optional when center is given"),
         "center": _XY("[x, y] centre of a fixed region, image pixels"),
         "roi_size": _INT("side of the region in image pixels (default 160, 48-640); smaller means more magnification"),
         "follow_track": _BOOL("re-centre the region on track_id in every frame (default false)"),
         "show_masks": _BOOL("draw outlines and track numbers (default true)")},
        ["start_frame", "end_frame"]),
    _fn("inspect_motion",
        "Numbers instead of pictures: for each track and frame its position, the step from the previous frame and its "
        "area, with missing frames marked, compared with the movie's typical step and with how the neighbours moved in "
        "the same frames (to tell a cell's own jump from a shift of the whole image). Also returns a plot of the "
        "trajectories. A large step or a sudden change of area is evidence, not proof of an error.",
        {"track_ids": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 4, "description": "1-4 tracks"},
         "start_frame": _INT("first frame"), "end_frame": _INT("last frame (at most 60 frames in one call)")},
        ["track_ids", "start_frame", "end_frame"]),
    _fn("inspect_lineage",
        "A track's life in the current tracking: first and last frame and where (and whether that is at the image border, "
        "where cells enter and leave), frames inside its life without a mask, and the tracks that end shortly before "
        "it starts or start shortly after it ends, close to it. Text only.",
        {"track_id": _INT("the track"),
         "temporal_window": _INT("how many frames before its start and after its end to search for other track ends (default 30)")},
        ["track_id"]),
    _fn("find_candidates",
        "Tracks that could be the same cell as this track where it ends (direction forward) or where it starts (backward): "
        "tracks starting (ending) within max_frame_gap frames and search_radius px, with distance, distance from where "
        "the track's motion points, and size. Also lists neighbours that go on through that moment and could have "
        "swallowed the cell (a merge) or taken its number. The ranking is geometry only, and none of the candidates "
        "may be right: the cell may have left the field, or simply have no mask for a while.",
        {"track_id": _INT("the track"), "direction": {"type": "string", "enum": ["forward", "backward"]},
         "frame": _INT("search as if the track ended (forward) or started (backward) at this frame; default: its real last / first frame"),
         "max_frame_gap": _INT("frames without a mask allowed in between (default 5)"),
         "search_radius": _NUM("radius in image pixels (default 50)"),
         "top_k": _INT("how many candidates (default 5)")},
        ["track_id", "direction"]),
    _fn("run_sam",
        "Ask the segmentation model SAM2 for a mask in one frame from points and/or a box: to see whether there is an "
        "object where no mask is, how far a cell really extends, or whether a mask holds one cell or two. With "
        "propagate_forward / propagate_backward SAM2 follows that object through the neighbouring frames, which tests "
        "whether a cell continues into another track and gives masks for frames where the cell has none. The result is "
        "a temporary mask (m1, m2, ...; one id for all its frames) shown in magenta, with its area and which detections "
        "it lies on; it changes nothing until apply_edit uses it. SAM2 always draws something: a mask on background, or "
        "one that drifts onto a neighbour while propagating, is common, so check the picture.",
        {"frame": _INT("frame of the prompt"),
         "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "description": "[[x, y], ...] in image pixels"},
         "point_labels": {"type": "array", "items": {"type": "integer"}, "description": "1 = on the object, 0 = not the object; default all 1"},
         "box": _BOX("[x0, y0, x1, y1] around the object, image pixels (optional)"),
         "propagate_forward": _INT("follow the object this many frames after `frame` (0-8, default 0)"),
         "propagate_backward": _INT("and this many frames before it (0-8, default 0)")},
        ["frame"]),
]

EDIT = _fn(
    "apply_edit",
    "Change the tracking. `edits` is a list applied in order as one transaction: if one edit is not valid, none is "
    "applied and the message says why. Each edit is an object with `operation` and that operation's fields:\n"
    "  link_tracks {source_track, target_track}: target is the same cell as source, later in time; target's masks get "
    "source's number. The source must end before the target starts.\n"
    "  unlink {track_id, frame}: the track is two cells; its masks from `frame` on become a new track.\n"
    "  swap_identities {track_a, track_b, frame}: from `frame` on the two tracks exchange their numbers (two cells that "
    "crossed and swapped).\n"
    "  delete_detection {track_id, start_frame, end_frame}: remove the track's masks in these frames (not a cell).\n"
    "  add_detection {frame, mask_id, track_id}: a cell without a mask gets one: a temporary mask of run_sam (mask_id, "
    "which must have a mask in this frame). With track_id it joins that track (which must have no mask in this "
    "frame); without, it is a new track. It takes background pixels only.\n"
    "  replace_mask {frame, track_id, mask_id, absorb}: redraw the track's mask in this frame from a temporary mask of "
    "run_sam; `absorb` lists other tracks whose masks here are pieces of this cell and go if the new mask covers them.\n"
    "  merge_detections {track_ids, start_frame, end_frame}: in these frames the masks of these tracks are pieces of one "
    "cell; they all get the first track's number.\n"
    "  split_detection {frame, track_id, points, assign}: the mask covers two cells; points [[x, y], [x, y]] lie one in "
    "each cell and every pixel goes to the nearer point. assign [a, b] names the tracks of the two parts (null = "
    "default: the first keeps track_id, the second is a new track).\n"
    "  undo {}: take back the last committed apply_edit (alone in its list).\n"
    "Returns what changed, the new version and the affected tracks.",
    {"edits": {"type": "array", "minItems": 1, "items": {"type": "object", "properties": {
        "operation": {"type": "string", "enum": list(OPS)},
        "source_track": {"type": "integer"}, "target_track": {"type": "integer"}, "track_id": {"type": "integer"},
        "track_a": {"type": "integer"}, "track_b": {"type": "integer"}, "frame": {"type": "integer"},
        "start_frame": {"type": "integer"}, "end_frame": {"type": "integer"}, "mask_id": {"type": "string"},
        "track_ids": {"type": "array", "items": {"type": "integer"}},
        "absorb": {"type": "array", "items": {"type": "integer"}},
        "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "assign": {"type": "array", "items": {"type": ["integer", "null"]}}}, "required": ["operation"]}},
     "expected_version": _INT("optional: the tracking version these edits were planned on; the call fails if it has moved on")},
    ["edits"])

DIV_OPS = ("set_parent", "clear_parent")


def _edit_div():
    """EDIT for a card whose cells divide: the two lineage edits, and what link_tracks does to a daughter."""
    import copy
    t = copy.deepcopy(EDIT)
    f = t["function"]
    f["description"] = f["description"].replace(
        "source's number. The source must end before the target starts.\n",
        "source's number. The source must end before the target starts. A target that was a daughter of the source is then "
        "no daughter any more (one cell going on, no division).\n").replace(
        "  undo {}:",
        "  set_parent {track_id, parent_track}: the cell of parent_track divided and track_id is one of the two cells it "
        "became. The mother must end before the daughter starts: a mother whose number runs on into a daughter is cut "
        "first (unlink at the first frame of the two cells).\n"
        "  clear_parent {track_id}: the track is not a daughter of the track the tracking has as its mother (that cell did "
        "not divide, or this is another cell).\n"
        "  A list that leaves a mother going on beside a track still called her daughter is not valid.\n"
        "  undo {}:")
    props = f["parameters"]["properties"]["edits"]["items"]["properties"]
    props["operation"]["enum"] = [o for o in OPS if o != "undo"] + list(DIV_OPS) + ["undo"]
    props["parent_track"] = {"type": "integer"}
    return t


FINISH = _fn(
    "finish",
    "End the episode. decision: corrected (you committed a repair), no_error (the tracker is right here; nothing "
    "changed), unresolved (something looks wrong but the evidence does not decide what; uncommitted or undone).",
    {"decision": {"type": "string", "enum": ["corrected", "no_error", "unresolved"]},
     "confidence": _NUM("your probability, 0-1, that the tracking of the flagged cells is now right"),
     "summary": {"type": "string", "description": "what happened to the flagged cells and which observations show it (obs ids)"}},
    ["decision", "confidence", "summary"])


MAX_FRAMES_V2 = 16        # harness v2: frames per inspect_frames call; a longer range is thinned, not refused
ZOOM_MIN_SIDE = 96        # harness v2: smallest zoom_in region (512 px wide: at most 5.3x; cells are 12-16 px, more is interpolation)


def _v2(tool):
    """A v1 tool definition with the v2 description."""
    import copy
    t = copy.deepcopy(tool)
    f = t["function"]
    if f["name"] == "zoom_in":
        f["description"] = ("One frame, one region, enlarged from the microscope's own pixels. For a small detail: an outline "
                            "that may hide a second cell, a faint cell without a mask, debris. The region is at least "
                            f"{ZOOM_MIN_SIDE} px a side (about 5x; more magnification shows nothing new). Returns the picture "
                            "and the detections in view.")
        f["parameters"]["properties"]["bbox"]["description"] = f"[x0, y0, x1, y1] in image pixels; grown to at least {ZOOM_MIN_SIDE} px a side"
    if f["name"] == "inspect_frames":
        f["description"] = (f"A region in several frames (at most {MAX_FRAMES_V2} pictures; a longer range is thinned to that many): "
                            "what happened before and after. The region is a square of roi_size px, either fixed in place "
                            "(centred on `center`, or on where `track_id` is in the middle of the range) so that movement, "
                            "neighbours and cells entering or leaving show, or, with follow_track, re-centred on the track in "
                            "every frame (in frames where the track has no mask the region stays at its nearest known position). "
                            "Returns one picture per frame.")
    if f["name"] == "inspect_lineage":
        f["description"] = ("A track's life in the current tracking, as text: first and last frame and where (and whether at the "
                            "image border, where cells enter and leave), frames inside its life without a mask, and at each end: "
                            "the tracks that end before it starts or start after it ends nearby (distance, distance from where "
                            "the track's motion points, size), and neighbours whose mask grows or shrinks right there (one mask "
                            "may have held two cells). The first message already gives this for the flagged tracks.")
    return t


def draws_disk(turns):
    """True when an apply_edit of these turns that went through drew a mask from a centre and radius. The edit grammar
    had that until 2026-11-25 (a disk is not a segmentation); episodes that used it are not training material."""
    for tr in turns:
        for c in tr["calls"]:
            if c["name"] != "apply_edit" or "| error]" in (c.get("result") or "").split("\n")[0]:
                continue
            a = c["arguments"]
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    continue
            for e in (a.get("edits") if isinstance(a, dict) else None) or []:
                if (isinstance(e, dict) and e.get("operation") in ("add_detection", "replace_mask")
                        and e.get("mask_id") is None and e.get("center") is not None):
                    return True
    return False


def _v2_div(tool):
    t = _v2(tool)
    f = t["function"]
    if f["name"] == "inspect_lineage":
        f["description"] = f["description"].replace(
            "(one mask may have held two cells). The first message", "(one mask may have held two cells), and its mother and "
            "daughters in the current tracking. The first message")
        assert "its mother and daughters" in f["description"]
    return t


def schemas(mode, version=1, divides=False):
    """divides: the card's human.divides. False leaves out everything about divisions (the tools as they were)."""
    edit = _edit_div() if divides else EDIT
    if mode not in ("agent", "hybrid", "near"):
        return [edit, FINISH]
    if version >= 2:
        return [(_v2_div if divides else _v2)(t) for t in EVIDENCE if t["function"]["name"] != "find_candidates"] + [edit, FINISH]
    if divides:
        import copy
        ev = copy.deepcopy(EVIDENCE)
        for t in ev:
            if t["function"]["name"] == "inspect_lineage":
                t["function"]["description"] = t["function"]["description"].replace(
                    "close to it. Text only.", "close to it, and its mother and daughters in the current tracking. Text only.")
        return ev + [edit, FINISH]
    return EVIDENCE + [edit, FINISH]


def schemas_for(card, mode="agent", version=2):
    """The tool schemas an episode on this card runs with: those of a card whose cells divide have the division edits
    (training rows must carry the list their episode saw)."""
    return schemas(mode, version, bool(card.human.get("divides")))


class Env:
    """One episode: a case (an event of the error screen), its State, the tool calls made so far."""

    def __init__(self, case, state, out_dir, mode="agent", max_calls=24, version=1):
        self.case, self.s, self.mode, self.max_calls, self.version = case, state, mode, max_calls, version
        self.card = state.card
        self.d = self.card.diameter
        self.step = self.card.measured["step_px"]
        self.focus = [int(i) for i in case["focus"]]
        if state.divides and case.get("frames"):
            state.scope = (int(case["frames"][0]), int(case["frames"][1]))
            state.scope_tracks = set(self.focus)
        self.out = Path(out_dir)
        (self.out / "images").mkdir(parents=True, exist_ok=True)
        self.n_obs = self.calls = 0
        self.finished = None
        self.log = []
        self.allowed = None       # a set of tool names: only these may be called (agentic_voi.py: a forced decision)
        self.inline = False       # pictures inside the tool results instead of a user turn after them (the student's format)
        self.visual_verify = False  # closed-loop visual verification: apply_edit returns post-edit frames around the edit
        self.dropped = set()      # ablation: tool names that are not offered (agentic_probe.py --drop-tools)
        self.no_report = False    # ablation: apply_edit without the report on the changed tracks (--no-report)

    # ---- plumbing

    def save(self, img, name):
        p = self.out / "images" / f"{name}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        return str(p)

    def call(self, name, args):
        """-> (text for the model, [image paths])"""
        self.n_obs += 1
        obs = f"obs_{self.n_obs:02d}"
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except Exception:
                args = None
        imgs, status = [], "ok"
        try:
            if not isinstance(args, dict):
                raise ValueError("the arguments are not a JSON object")
            names = [t["function"]["name"] for t in schemas(self.mode, self.version, self.s.divides)
                     if (self.allowed is None or t["function"]["name"] in self.allowed) and t["function"]["name"] not in self.dropped]
            if name not in names:
                raise ValueError(f"unknown tool {name!r}; tools: {', '.join(names)}")
            if name != "finish":
                if self.calls >= self.max_calls:
                    raise ValueError("no tool calls remain: call finish now")
                self.calls += 1
            text, pics = getattr(self, "t_" + name)(args)
            imgs = [self.save(im, f"{obs}_{k}") for k, im in enumerate(pics)]
        except (EditError, ValueError, KeyError, TypeError, IndexError) as ex:
            status, text = "error", (f"missing argument {ex}" if isinstance(ex, KeyError) else str(ex))
        except Exception as ex:      # a tool that breaks must say so, not end the episode
            status, text = "error", f"{name} failed inside the harness: {type(ex).__name__}: {ex}"
        left = self.max_calls - self.calls
        text = f"[{obs} | {name} | tracking v{self.s.version} | {status}]\n{text}"
        if name != "finish" and left <= 5:
            text += f"\n({left} tool call{'s' * (left != 1)} left before finish)"
        self.log.append({"obs": obs, "name": name, "args": args, "status": status, "text": text, "images": imgs,
                         "version": self.s.version})
        return text, imgs

    def _f(self, a, key="frame", default=None):
        v = a.get(key, default)
        if v is None:
            raise KeyError(key)
        f = int(round(float(v)))
        if not 0 <= f < self.s.n:
            raise ValueError(f"{key} {f} is outside the movie (frames 0..{self.s.n - 1})")
        return f

    def _dets(self, f, box, limit=30):
        x0, y0, x1, y1 = box
        d = [(i, v) for i, v in self.s.fs[f].items() if x0 <= v[1] <= x1 and y0 <= v[0] <= y1]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        d.sort(key=lambda iv: np.hypot(iv[1][1] - cx, iv[1][0] - cy))
        s = "; ".join(f"{i} ({v[1]:.0f},{v[0]:.0f}) {v[2]} px" for i, v in d[:limit])
        return (s or "none") + (f"; and {len(d) - limit} more" if len(d) > limit else "")

    def region(self):
        y0, x0, y1, x1 = self.case["crop"]
        return x0, y0, x1, y1

    # ---- evidence

    def t_zoom_in(self, a):
        f = self._f(a)
        b = a["bbox"]
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            raise ValueError("bbox must be [x0, y0, x1, y1] in image pixels")
        out_px = 768
        if self.version >= 2:
            out_px = 512
            box = V.clip_box(b, self.s.H, self.s.W, min_side=ZOOM_MIN_SIDE)
        else:
            box = V.clip_box(b, self.s.H, self.s.W)
        show = bool(a.get("show_masks", True))
        s = out_px / max(box[2] - box[0], box[3] - box[1])
        img, _ = V.view(self.s, f, box, out_px, masks=show, focus=self.focus,
                        title=f"frame {f} | x {box[0]}-{box[2]}, y {box[1]}-{box[3]} | {s:.1f}x | " +
                              (f"tracking v{self.s.version}" if show else "raw image, no outlines"))
        return (f"Frame {f}, region x {box[0]}-{box[2]}, y {box[1]}-{box[3]} at {s:.1f} display px per image px"
                f"{'' if show else ', raw image without outlines'}.\nDetections centred in the region (track (x,y) area): "
                f"{self._dets(f, box)}."), [img]

    def t_inspect_frames(self, a):
        f0, f1 = self._f(a, "start_frame"), self._f(a, "end_frame")
        if f1 < f0:
            raise ValueError("end_frame is before start_frame")
        stride = max(1, int(a.get("stride") or 1))
        frames = list(range(f0, f1 + 1, stride))
        thinned = ""
        if self.version >= 2 and len(frames) > MAX_FRAMES_V2:
            asked = len(frames)
            stride = -(-(f1 - f0 + 1) // MAX_FRAMES_V2)
            frames = list(range(f0, f1 + 1, stride))
            thinned = f" (the call asked for {asked} frames; thinned to stride {stride})"
        elif len(frames) > MAX_FRAMES:
            if self.version < 2:
                raise ValueError(f"frames {f0}-{f1} with stride {stride} are {len(frames)} frames; at most {MAX_FRAMES} per call: "
                                 f"use stride {-(-(f1 - f0 + 1) // MAX_FRAMES)} or a shorter range, and call again for the rest")
        tile = 512 if len(frames) <= 8 else 384
        side = int(min(640, max(48, float(a.get("roi_size") or 160))))
        tid = a.get("track_id")
        follow = bool(a.get("follow_track", False))
        show = bool(a.get("show_masks", True))
        if tid is not None:
            tid = int(tid)
            fr = self.s.frames_of(tid)
        if follow and tid is None:
            raise ValueError("follow_track needs track_id")
        if a.get("center") is not None and not follow:
            cx, cy = (float(v) for v in a["center"])
            centre = lambda f: (cx, cy, None)
        elif tid is not None:
            def at(f):   # the track's position at f, else at the nearest frame where it has a mask
                g = min(fr, key=lambda x: abs(x - f))
                p = self.s.pos(tid, g)
                return p[0], p[1], (None if g == f else g)
            if follow:
                centre = at
            else:
                mid = at(frames[len(frames) // 2])
                centre = lambda f: (mid[0], mid[1], None)
        else:
            x0, y0, x1, y1 = self.region()
            centre = lambda f: ((x0 + x1) / 2, (y0 + y1) / 2, None)
        pics, lines = [], []
        focus = set(self.focus) | ({tid} if tid is not None else set())
        for f in frames:
            x, y, held = centre(f)
            box = V.square(x, y, side, self.s.H, self.s.W)
            note = ""
            if tid is not None:
                p = self.s.pos(tid, f)
                note = f" | track {tid} " + (f"at ({p[0]:.0f},{p[1]:.0f}), {p[2]} px" if p else "has no mask")
                if held is not None:
                    note += f" (region held where it was in frame {held})"
            img, _ = V.view(self.s, f, box, tile, masks=show, focus=focus, title=f"frame {f} | x {box[0]}-{box[2]}, y {box[1]}-{box[3]}" + note)
            pics.append(img)
            lines.append(f"frame {f}: region x {box[0]}-{box[2]}, y {box[1]}-{box[3]}{note}; tracks in view: "
                         + (", ".join(str(i) for i, v in sorted(self.s.fs[f].items()) if box[0] <= v[1] <= box[2] and box[1] <= v[0] <= box[3]) or "none"))
        how = "re-centred on the track in every frame" if follow else "fixed in place"
        return (f"{len(frames)} frames{thinned}, a {side} px region {how}, {tile / side:.1f} display px per image px"
                f"{'' if show else ', raw images without outlines'}; one picture per frame, in order.\n" + "\n".join(lines)), pics

    def t_inspect_motion(self, a):
        ids = [int(i) for i in a["track_ids"]]
        if not 1 <= len(ids) <= 4:
            raise ValueError("track_ids takes 1 to 4 tracks")
        f0, f1 = self._f(a, "start_frame"), self._f(a, "end_frame")
        if f1 < f0:
            raise ValueError("end_frame is before start_frame")
        if f1 - f0 + 1 > 60:
            raise ValueError(f"frames {f0}-{f1} are {f1 - f0 + 1} frames; at most 60 per call")
        out = [f"Typical step between consecutive frames in this movie: median {self.step['median']:.1f} px, 90% below "
               f"{self.step['p90']:.1f} px, 99% below {self.step['p99']:.1f} px. A cell is about {self.d:.0f} px across "
               f"(area {self.card.measured['cell_area_px']['p5']}-{self.card.measured['cell_area_px']['p95']} px)."]
        paths, allpts = [], []
        for k, i in enumerate(ids):
            fr = [f for f in self.s.frames_of(i) if f0 <= f <= f1]
            life = self.s.frames_of(i)
            out.append(f"\nTrack {i} (exists in frames {life[0]}-{life[-1]}):")
            if not fr:
                out.append(f"  no mask in frames {f0}-{f1}")
                continue
            rows, steps, prev = [], [], None
            for f in range(max(f0, life[0]), min(f1, life[-1]) + 1):
                p = self.s.pos(i, f)
                if p is None:
                    rows.append(f"  f{f}: no mask")
                    continue
                txt = f"  f{f}: ({p[0]:.1f},{p[1]:.1f}) area {p[2]}"
                if prev is not None:
                    g, q = prev
                    st = float(np.hypot(p[0] - q[0], p[1] - q[1]))
                    per = st / (f - g)
                    steps.append((per, g, f, p[0] - q[0], p[1] - q[1]))
                    txt += f" step {st:.1f}" + (f" over {f - g} frames" if f - g > 1 else "")
                    if per > self.step["p99"]:
                        txt += "  << above the 99% step"
                    if q[2] and not 0.6 <= p[2] / q[2] <= 1.67:
                        txt += f"  << area x{p[2] / q[2]:.2f}"
                rows.append(txt)
                prev = (f, p)
            out += rows
            if steps:
                big = max(steps)
                nb = self._drift(i, big[1], big[2])
                out.append(f"  summary: {len(fr)} masks, median step {np.median([s[0] for s in steps]):.1f} px, largest "
                           f"{big[0]:.1f} px/frame between frames {big[1]} and {big[2]} (dx {big[3]:+.1f}, dy {big[4]:+.1f})" +
                           (f"; in the same frames the {nb[0]} neighbouring tracks within {6 * self.d:.0f} px moved a median of "
                            f"dx {nb[1]:+.1f}, dy {nb[2]:+.1f}" if nb else "; no neighbouring track to compare with"))
            pts = [(self.s.pos(i, f)[0], self.s.pos(i, f)[1], f) for f in fr]
            lab = {0, len(pts) - 1} | (set(range(len(pts))) if len(pts) <= 10 else set(range(0, len(pts), 5)))
            paths.append((V.TRACK_COLOURS[k % len(V.TRACK_COLOURS)],
                          [(x, y, (f"{i}:f{f}" if n in (0, len(pts) - 1) else f"f{f}") if n in lab else "") for n, (x, y, f) in enumerate(pts)]))
            allpts += [(x, y) for x, y, _ in pts]
        pics = []
        if allpts:
            xs, ys = [p[0] for p in allpts], [p[1] for p in allpts]
            side = max(96, max(xs) - min(xs) + 50, max(ys) - min(ys) + 50)
            box = V.square((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, side, self.s.H, self.s.W)
            img, _ = V.view(self.s, f1, box, 640, masks=False, paths=paths, dim=0.55,
                            title=f"trajectories, frames {f0}-{f1}, drawn over frame {f1} (dimmed); labels are track:frame")
            pics.append(img)
        return "\n".join(out), pics

    def _drift(self, i, g, f):
        p = self.s.pos(i, g)
        d = [(self.s.fs[f][j][1] - v[1], self.s.fs[f][j][0] - v[0]) for j, v in self.s.fs[g].items()
             if j != i and j in self.s.fs[f] and np.hypot(v[1] - p[0], v[0] - p[1]) <= 6 * self.d]
        if not d:
            return None
        return len(d), float(np.median([x for x, _ in d])) / (f - g), float(np.median([y for _, y in d])) / (f - g)

    def _border(self, x, y):
        return float(min(x, y, self.s.W - 1 - x, self.s.H - 1 - y))

    def _end_text(self, f, p, first):
        if (first and f == 0) or (not first and f == self.s.n - 1):
            return f"the {'first' if first else 'last'} frame of the movie, so nothing is known {'before' if first else 'after'} it"
        b = self._border(p[0], p[1])
        inside = (" (inside the field: a cell starts there only as a daughter of a cell that divided)" if first else
                  " (inside the field: a cell's track ends there only where the cell divides)") if self.s.divides else \
            " (inside the field: a cell does not appear or vanish there by itself)"
        return f"{b:.0f} px from the image border" + (" (at the border: cells enter and leave the field here)" if b < 1.6 * self.d else inside)

    def _kin_line(self, i, fr, fwd):
        """One line on the mother (fwd False) or the daughters (fwd True) of track i in the current tracking."""
        s = self.s
        if not fwd:
            m = s.parent.get(i)
            if m is None:
                return "  Mother in the current tracking: none (the track is nobody's daughter)."
            fm = s.frames_of(m)
            pm, p = s.pos(m, fm[-1]), s.pos(i, fr[0])
            sis = [k for k in s.kids(m) if k != i]
            return (f"  Mother in the current tracking: track {m} (frames {fm[0]}-{fm[-1]}; ends at ({pm[0]:.0f},{pm[1]:.0f}), area {pm[2]} px, "
                    f"{np.hypot(pm[0] - p[0], pm[1] - p[1]):.0f} px from where this track starts)"
                    + (f"; sister{'s' * (len(sis) > 1)}: track {', '.join(map(str, sis))}." if sis else "; no sister: this is her only daughter."))
        kids = s.kids(i)
        if not kids:
            return "  Daughters in the current tracking: none."
        p = s.pos(i, fr[-1])
        parts, firsts = [], []
        for k in kids:
            fk = s.frames_of(k)
            q = s.pos(k, fk[0])
            firsts.append(q)
            parts.append(f"track {k} (starts in frame {fk[0]} at ({q[0]:.0f},{q[1]:.0f}), area {q[2]} px, "
                         f"{np.hypot(q[0] - p[0], q[1] - p[1]):.0f} px from this end; spans {fk[0]}-{fk[-1]})")
        tail = ""
        if len(kids) == 2:
            tail = (f"; they start {np.hypot(firsts[0][0] - firsts[1][0], firsts[0][1] - firsts[1][1]):.0f} px apart, and their areas "
                    f"add up to {firsts[0][2] + firsts[1][2]} px against {p[2]} px of this track's last mask")
        elif len(kids) == 1:
            tail = "; one daughter only"
        return "  Daughters in the current tracking: " + "; ".join(parts) + tail + "."

    def _motion_at(self, i, fr, f, fwd):
        """Mean velocity (px per frame, forward in time) over the track's last (fwd) or first four masks around f."""
        hist = [g for g in fr if (g <= f if fwd else g >= f)]
        hist = hist[-4:] if fwd else hist[:4]
        if len(hist) < 2:
            return 0.0, 0.0
        a0, a1 = self.s.pos(i, hist[0]), self.s.pos(i, hist[-1])
        dt = hist[-1] - hist[0]
        return (a1[0] - a0[0]) / dt, (a1[1] - a0[1]) / dt

    def _end_lines(self, i, fr, fwd, win):
        """Text about one end of a track: candidates on the other side of it, and neighbours that grow or shrink there."""
        e = fr[-1] if fwd else fr[0]
        p = self.s.pos(i, e)
        v = self._motion_at(i, fr, e, fwd)
        word = "End" if fwd else "Start"
        out = [f"{word}: frame {e} at ({p[0]:.0f},{p[1]:.0f}), area {p[2]} px, {self._end_text(e, p, not fwd)}; "
               f"motion over its {'last' if fwd else 'first'} masks dx {v[0]:+.1f}, dy {v[1]:+.1f} px per frame."]
        if self.s.divides:
            out.append(self._kin_line(i, fr, fwd))
        if (fwd and e == self.s.n - 1) or (not fwd and e == 0):
            return out
        sg = 1 if fwd else -1
        R_ = 4 * self.d
        cands = []
        for j, fj in self.s.tracks().items():
            if j == i:
                continue
            g = fj[0] if fwd else fj[-1]
            dt = sg * (g - e)
            if not 1 <= dt <= win:
                continue
            q = self.s.pos(j, g)
            dist = float(np.hypot(q[0] - p[0], q[1] - p[1]))
            if dist > R_ + self.step["p99"] * (dt - 1):
                continue
            pred = float(np.hypot(q[0] - (p[0] + v[0] * (g - e)), q[1] - (p[1] + v[1] * (g - e))))
            kin = " [its daughter]" if fwd and self.s.parent.get(j) == i else " [its mother]" if not fwd and self.s.parent.get(i) == j else ""
            cands.append((dt, dist, f"track {j}{kin} {'starts' if fwd else 'ends'} in frame {g} at ({q[0]:.0f},{q[1]:.0f}): {dt - 1} frame"
                                    f"{'s' * (dt != 2)} in between, {dist:.0f} px away, {pred:.0f} px from where the motion points, "
                                    f"area x{q[2] / max(p[2], 1):.2f}, spans {fj[0]}-{fj[-1]}"))
        cands.sort(key=lambda c: (c[1] + self.step["median"] * c[0], c[0]))
        out.append(f"  Tracks that {'start after it ends' if fwd else 'end before it starts'} (within {win} frames, nearby): "
                   + ("; ".join(c[2] for c in cands[:5]) if cands else "none") + ".")
        g = e + sg
        if 0 <= g < self.s.n:
            nb = []
            for dist, j in self.s.near(g, p[0], p[1], 3 * self.d, skip=(i,)):
                if j in self.s.fs[e]:
                    ae, ag = self.s.fs[e][j][2], self.s.fs[g][j][2]
                    r = ag / max(ae, 1) if fwd else ae / max(ag, 1)
                    nb.append(f"track {j} {dist:.0f} px away, area {ae} px in frame {e}, {ag} px in frame {g}"
                              + ("  << grows" if r >= 1.4 else "  << shrinks" if r <= 0.7 else ""))
            out.append(f"  Neighbours across frames {min(e, g)}-{max(e, g)}: " + ("; ".join(nb[:4]) if nb else "none within 3 cell diameters") + ".")
        return out

    def t_inspect_lineage(self, a):
        if self.version >= 2:
            return self._lineage_v2(int(a["track_id"]), max(1, int(a.get("temporal_window") or 30))), []
        i = int(a["track_id"])
        fr = self.s.frames_of(i)
        win = max(1, int(a.get("temporal_window") or 30))
        b, e = fr[0], fr[-1]
        pb, pe = self.s.pos(i, b), self.s.pos(i, e)
        gaps = self.s.gaps(i)
        out = [f"Track {i} in tracking v{self.s.version}: frames {b}-{e}, {len(fr)} masks.",
               f"Starts in frame {b} at ({pb[0]:.0f},{pb[1]:.0f}), area {pb[2]} px: {self._end_text(b, pb, True)}.",
               f"Ends in frame {e} at ({pe[0]:.0f},{pe[1]:.0f}), area {pe[2]} px: {self._end_text(e, pe, False)}.",
               "Frames inside its life without a mask: " + (", ".join(f"{x}-{y}" if y > x else str(x) for x, y in gaps) or "none") + ".",
               "Parent and daughters: none. This tracker links no divisions, and these cells do not divide."
               if not self.card.human.get("divides") else self._kin_line(i, fr, False).strip() + "\n" + self._kin_line(i, fr, True).strip()]
        R_ = 4 * self.d
        tr = self.s.tracks()
        for first, f0, p in ((True, b, pb), (False, e, pe)):
            near = []
            for j, fj in tr.items():
                if j == i:
                    continue
                g = fj[-1] if first else fj[0]
                dt = (f0 - g) if first else (g - f0)
                if 1 <= dt <= win:
                    q = self.s.pos(j, g)
                    dist = float(np.hypot(q[0] - p[0], q[1] - p[1]))
                    if dist <= R_:
                        near.append((dt, dist, f"track {j} ({'ends' if first else 'starts'} in frame {g} at ({q[0]:.0f},{q[1]:.0f}), "
                                               f"{dist:.0f} px away, {dt - 1} frame{'s' * (dt != 2)} in between; it spans {fj[0]}-{fj[-1]})"))
            what = (f"Tracks that end within {win} frames before its start, within {R_:.0f} px of where it starts"
                    if first else f"Tracks that start within {win} frames after its end, within {R_:.0f} px of where it ends")
            out.append(what + ": " + ("; ".join(s for *_, s in sorted(near)[:6]) if near else "none") + ".")
            nb = self.s.near(f0, p[0], p[1], 3 * self.d, skip=(i,))[:4]
            out.append(f"Nearest other detections in frame {f0}: " + ("; ".join(f"track {j} {dd:.0f} px away" for dd, j in nb) or f"none within {3 * self.d:.0f} px") + ".")
        mine = [l for c in self.s.commits for l in c["log"] if f"track {i} " in l or f"track {i}," in l or l.endswith(f"track {i}")]
        if mine:
            out.append("Edits so far that involve it: " + " | ".join(mine))
        return "\n".join(out), []

    def _lineage_v2(self, i, win=30):
        fr = self.s.frames_of(i)
        gaps = self.s.gaps(i)
        out = [f"Track {i} in tracking v{self.s.version}: frames {fr[0]}-{fr[-1]}, {len(fr)} masks; frames inside its life without a "
               "mask: " + (", ".join(f"{x}-{y}" if y > x else str(x) for x, y in gaps) or "none") + "."]
        out += self._end_lines(i, fr, False, win) + self._end_lines(i, fr, True, win)
        mine = [l for c in self.s.commits for l in c["log"] if f"track {i} " in l or f"track {i}," in l or l.endswith(f"track {i}")]
        if mine:
            out.append("Edits so far that involve it: " + " | ".join(mine))
        return "\n".join(out)

    def t_find_candidates(self, a):
        i = int(a["track_id"])
        fr = self.s.frames_of(i)
        fwd = str(a.get("direction", "forward")).lower() != "backward"
        gap = max(0, int(a.get("max_frame_gap", 5) if a.get("max_frame_gap") is not None else 5))
        rad = float(a.get("search_radius") or 50)
        k = max(1, int(a.get("top_k") or 5))
        e = self._f(a, "frame", fr[-1] if fwd else fr[0])
        if e not in fr:
            raise ValueError(f"track {i} has no mask in frame {e} (it spans {fr[0]}-{fr[-1]})")
        sg = 1 if fwd else -1
        p = self.s.pos(i, e)
        hist = [f for f in fr if (f <= e if fwd else f >= e)]
        hist = hist[-4:] if fwd else hist[:4]
        v = (0.0, 0.0)
        if len(hist) >= 2:
            a0, a1 = self.s.pos(i, hist[0]), self.s.pos(i, hist[-1])
            dt = hist[-1] - hist[0]
            v = ((a1[0] - a0[0]) / dt, (a1[1] - a0[1]) / dt)       # px per frame, forward in time
        real_end = e == (fr[-1] if fwd else fr[0])
        out = [f"Track {i} {'ends' if fwd else 'starts'} in frame {e}" + ("" if real_end else f" (taken as its {'end' if fwd else 'start'}; it really spans {fr[0]}-{fr[-1]})")
               + f" at ({p[0]:.0f},{p[1]:.0f}), area {p[2]} px, {self._border(p[0], p[1]):.0f} px from the image border; "
               f"its motion over its {'last' if fwd else 'first'} frames is dx {v[0]:+.1f}, dy {v[1]:+.1f} px per frame."]
        if (fwd and e == self.s.n - 1) or (not fwd and e == 0):
            return out[0] + f" That is the {'last' if fwd else 'first'} frame of the movie: there is nothing to continue into.", []
        cands, marks = [], []
        for j, fj in self.s.tracks().items():
            if j == i:
                continue
            g = fj[0] if fwd else fj[-1]
            dt = sg * (g - e)
            if not 1 <= dt <= gap + 1:
                continue
            q = self.s.pos(j, g)
            dist = float(np.hypot(q[0] - p[0], q[1] - p[1]))
            if dist > rad:
                continue
            pred = float(np.hypot(q[0] - (p[0] + v[0] * (g - e)), q[1] - (p[1] + v[1] * (g - e))))
            cands.append((dist, j, g, dt, q, pred, fj))
        cands.sort()
        out.append(f"\nTracks that {'start' if fwd else 'end'} within {gap + 1} frames {'after' if fwd else 'before'} frame {e} and within {rad:.0f} px"
                   f" ({len(cands)} found{', nearest first' if cands else ''}):")
        for dist, j, g, dt, q, pred, fj in cands[:k]:
            out.append(f"  track {j}: {'starts' if fwd else 'ends'} in frame {g} at ({q[0]:.0f},{q[1]:.0f}), {dt - 1} frame{'s' * (dt != 2)} without a mask in between, "
                       f"{dist:.1f} px from track {i}'s {'end' if fwd else 'start'}, {pred:.1f} px from where its motion points, "
                       f"area {q[2]} px (x{q[2] / p[2]:.2f}), spans {fj[0]}-{fj[-1]} ({len(fj)} masks)")
            marks.append((q[0], q[1], f"{j}@f{g}", V.GREEN))
        if not cands:
            out.append("  none")
        g = e + sg
        nb = []
        for dist, j in self.s.near(g, p[0], p[1], rad, skip=(i,)):
            if j in self.s.fs[e]:
                qe, qg = self.s.pos(j, e), self.s.pos(j, g)
                nb.append(f"  track {j}: {dist:.1f} px away in frame {g} ({np.hypot(qe[0] - p[0], qe[1] - p[1]):.1f} px in frame {e}), "
                          f"area {qe[2]} -> {qg[2]} px (x{qg[2] / qe[2]:.2f})")
        out.append(f"\nNeighbours that go on from frame {e} to frame {g} within {rad:.0f} px (a neighbour whose area grows when the "
                   f"track {'ends' if fwd else 'starts'} may hold both cells in one mask):")
        out += nb[:k] or ["  none"]
        own = self.s.pos(i, g)
        if own:
            out.append(f"\nTrack {i} itself goes on in frame {g} at ({own[0]:.0f},{own[1]:.0f}), area {own[2]} px.")
        side = min(640, max(120, 2 * rad + 40))
        box = V.square(p[0], p[1], side, self.s.H, self.s.W)
        img, _ = V.view(self.s, e, box, 640, focus=set(self.focus) | {i}, marks=marks,
                        title=f"frame {e}: track {i} {'ends' if fwd else 'starts'} here; green crosses: where candidates {'start' if fwd else 'end'} (track@frame)")
        return "\n".join(out), [img]

    def t_run_sam(self, a):
        f = self._f(a)
        pts = a.get("points") or []
        if not isinstance(pts, list) or any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in pts):
            raise ValueError("points must be [[x, y], ...] in image pixels")
        lbl = a.get("point_labels") or [1] * len(pts)
        if len(lbl) != len(pts):
            raise ValueError("point_labels needs one label per point")
        box = a.get("box")
        if box is not None and (not isinstance(box, (list, tuple)) or len(box) != 4):
            raise ValueError("box must be [x0, y0, x1, y1] in image pixels")
        pos = [(float(x), float(y)) for (x, y), l in zip(pts, lbl) if int(l)]
        neg = [(float(x), float(y)) for (x, y), l in zip(pts, lbl) if not int(l)]
        if not pos and box is None:
            raise ValueError("give at least one point with label 1, or a box")
        for x, y in pos + neg:
            if not (0 <= x < self.s.W and 0 <= y < self.s.H):
                raise ValueError(f"point ({x:.0f},{y:.0f}) is outside the image ({self.s.W} x {self.s.H} px)")
        fw = min(8, max(0, int(a.get("propagate_forward") or 0)))
        bw = min(8, max(0, int(a.get("propagate_backward") or 0)))
        if box is not None:
            bx = [min(float(box[0]), float(box[2])), min(float(box[1]), float(box[3])), max(float(box[0]), float(box[2])), max(float(box[1]), float(box[3]))]
            cx, cy, ext = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, max(bx[2] - bx[0], bx[3] - bx[1])
        else:
            bx = None
            cx, cy, ext = float(np.mean([p[0] for p in pos])), float(np.mean([p[1] for p in pos])), self.d
        side = min(384, max(192, 2 * ext + 64, (6 * self.step["p99"] + 96) if fw or bw else 0))
        x0, y0, x1, y1 = V.square(cx, cy, side, self.s.H, self.s.W)
        res = sam.request(self.card.images_dir, f, (y0, x0, y1, x1), bx, pos, neg, fw, bw)
        frames, scores = {}, {}
        for g, (m, sc) in sorted(res.items()):
            if m.any():
                ys, xs = np.nonzero(m)
                frames[g] = (y0 + int(ys.min()), x0 + int(xs.min()), m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())
                scores[g] = sc
        if not frames:
            return "SAM2 returned an empty mask in every frame: it found no object at this prompt.", []
        name = self.s.add_temp(frames, scores)
        cell = self.card.measured["cell_area_px"]
        out = [f"Temporary mask {name} (magenta): prompt in frame {f}" + (f", followed {bw} frames back and {fw} forward" if fw or bw else "")
               + f". A single cell here is about {cell['p5']}-{cell['p95']} px. Nothing is changed until apply_edit uses it."]
        pics = []
        for g in sorted(res):
            if g not in frames:
                out.append(f"  frame {g}: no mask (SAM2 lost the object)")
                continue
            full = self.s.temp_mask(name, g)
            area = int(full.sum())
            ys, xs = np.nonzero(full)
            lab = self.s.labels(g)
            ids, n = np.unique(lab[full], return_counts=True)
            parts = []
            for j, c in sorted(zip(ids.tolist(), n.tolist()), key=lambda t: -t[1]):
                if c < 0.05 * area:
                    continue
                parts.append(f"{100 * c / area:.0f}% on no mask" if j == 0 else
                             f"{100 * c / area:.0f}% on track {j} (covering {100 * c / self.s.fs[g][j][2]:.0f}% of that mask)")
            out.append(f"  frame {g}: {area} px at ({xs.mean():.0f},{ys.mean():.0f})" + (f", SAM2 score {scores[g]:.2f}" if scores[g] is not None else "")
                       + "; " + ", ".join(parts))
        marks = [(x, y, "", V.GREEN) for x, y in pos] + [(x, y, "", (70, 70, 255)) for x, y in neg]
        vbox = V.square(cx, cy, max(120, min(side, 200)), self.s.H, self.s.W)
        if f in frames:
            img, _ = V.view(self.s, f, vbox, 640, focus=self.focus, temps=[(name, self.s.temp_mask(name, f))], marks=marks,
                            title=f"frame {f}: {name} (magenta) from the prompt (green cross = on the object, red = not)")
            pics.append(img)
        rest = [g for g in sorted(frames) if g != f]
        if rest:
            tiles = [V.view(self.s, g, (x0, y0, x1, y1), 384, focus=self.focus, temps=[(name, self.s.temp_mask(name, g))], title=f"frame {g}: {name}")[0] for g in rest]
            pics.append(V.sheet(tiles, cols=4 if len(tiles) > 6 else 3))
            out.append(f"The second picture shows {name} in the other frames ({', '.join(map(str, rest))}), all on the same region.")
        return "\n".join(out), pics

    # ---- state

    def t_apply_edit(self, a):
        edits = a.get("edits")
        if isinstance(edits, dict):
            edits = [edits]
        if not isinstance(edits, list) or not edits or not all(isinstance(e, dict) for e in edits):
            raise ValueError("edits must be a list of edit objects, each with an operation")
        v = self.s.version
        if a.get("expected_version") is not None and int(a["expected_version"]) != v:
            raise ValueError(f"the tracking is at v{v}, not v{a['expected_version']}: look at the current state and plan the edits again")
        if any(e.get("operation") == "undo" for e in edits):
            if len(edits) != 1:
                raise ValueError("undo must be alone in its list")
            log = self.s.undo()
            return f"Undone: the tracking is back at v{self.s.version}. Taken back: " + " | ".join(log), []
        log = self.s.commit(edits)
        text = "\n".join(log) + f"\nCommitted {len(edits)} edit{'s' * (len(edits) != 1)}: tracking v{v} -> v{self.s.version}."
        if self.version >= 2 and not self.no_report:
            text += "\n" + self._after_report()
        pics = []
        if self.visual_verify:
            vnote, pics = self._after_visual()
            if vnote:
                text += "\n" + vnote
        return text, pics

    def _after_visual(self):
        """Closed-loop visual verification: render the edited frames (with +-1 context frame) tightly around the
        changed tracks, each changed track in a distinct colour so mask placement and ID continuity are directly visible."""
        c = self.s.commits[-1]
        key_frames = set()
        op_ids = set()
        for o in c["ops"]:
            f0, f1 = int(o["f0"]), int(o["f1"])
            if o["op"] == "relabel" and f1 - f0 > 6:
                key_frames.add(f0)
            else:
                key_frames.update(range(f0, min(f1, f0 + 6) + 1))
            for k in ("id", "old", "new"):
                if o.get(k) is not None and int(o[k]) > 0:
                    op_ids.add(int(o[k]))
            for tid in (o.get("ids") or ()):
                if tid is not None and int(tid) > 0:
                    op_ids.add(int(tid))
        if not key_frames and self.s.divides:
            was, now = c["parent"], self.s.parent
            changed_d = [d for d in set(was) | set(now) if was.get(d) != now.get(d)]
            for d in changed_d:
                fr = self.s.frames_of(d)
                if fr:
                    key_frames.add(fr[0])
                op_ids.add(int(d))
                for m in (was.get(d), now.get(d)):
                    if m is not None:
                        op_ids.add(int(m))
        if not key_frames:
            return "", []
        lo = max(0, min(key_frames) - 1)
        hi = min(self.s.n - 1, max(key_frames) + 1)
        all_f = list(range(lo, hi + 1))
        if len(all_f) <= 5:
            frames = all_f
        else:
            must = sorted({lo, min(key_frames), max(key_frames), hi})
            rest = [f for f in all_f if f not in must]
            mid = rest[len(rest) // 2] if rest else must[len(must) // 2]
            frames = sorted(set(must) | {mid})[:5]

        changed = set()
        for f in sorted(key_frames):
            old = c["old_fs"].get(f, {})
            new = self.s.fs[f]
            changed |= {i for i in set(old) | set(new) if i > 0 and old.get(i) != new.get(i)}
        changed |= {i for i in op_ids if i > 0 and any(i in self.s.fs[f] for f in frames)}
        pts = []
        for f in frames:
            for i in changed:
                p = self.s.pos(i, f)
                if p:
                    pts.append((p[0], p[1]))
                elif f in c["old_fs"] and i in c["old_fs"][f]:
                    v = c["old_fs"][f][i]
                    pts.append((float(v[1]), float(v[0])))
        if not pts:
            return "", []
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        side = int(min(260, max(84, 7 * self.d, (max(xs) - min(xs)) + 4 * self.d, (max(ys) - min(ys)) + 4 * self.d)))
        box = V.square(cx, cy, side, self.s.H, self.s.W)
        active = sorted(i for i in changed if any(i in self.s.fs[f] for f in frames))
        cmap = {tid: V.TRACK_COLOURS[k % len(V.TRACK_COLOURS)] for k, tid in enumerate(active)}
        pics = []
        for f in frames:
            im, _ = V.view(self.s, f, box, 448, masks=True, focus=active, colours=cmap,
                           title=f"after edit v{self.s.version} | frame {f}")
            pics.append(im)
        note = (f"After-edit pictures (tracking v{self.s.version}, frames {', '.join(map(str, frames))}, "
                f"region x {box[0]}-{box[2]}, y {box[1]}-{box[3]}; changed tracks {', '.join(map(str, active)) or 'none'} "
                f"in distinct colours): check the masks and track numbers across frames before calling finish.")
        return note, pics

    def _after_report(self):
        """The tracks the last commit changed, around the frames it changed: span, missing frames, largest step."""
        c = self.s.commits[-1]
        touched = sorted(c["old_fs"])
        ids = set()
        for f in touched:
            old, new = c["old_fs"][f], self.s.fs[f]
            ids |= {i for i in set(old) | set(new) if old.get(i) != new.get(i)}
        ids.discard(-1)
        pix = set(ids)                        # the tracks whose masks changed
        kin = {}                              # track -> its mother and daughters, for the tracks whose kin this commit changed
        if self.s.divides:
            was, now = c["parent"], self.s.parent
            moved = {x for d in set(was) | set(now) if was.get(d) != now.get(d) for x in (d, was.get(d), now.get(d)) if x is not None}
            for i in sorted(ids | moved):
                k = self.s.kids(i)
                t = "; ".join(([f"daughter of track {now[i]}"] if i in now else []) +
                              ([f"mother of track{'s' * (len(k) > 1)} {', '.join(map(str, k))}"] if k else []))
                if t or i in moved:
                    kin[i] = t or "no mother and no daughters now"
            ids |= moved
        if not touched:                       # only the parent table changed: no frames to report on
            lo, hi = 0, -1
        else:
            lo = touched[0] - 10              # a relabel runs to the end of the movie: report the frames around where it starts
            hi = min(touched[-1], touched[0] + 20) + 10
        lines = []
        for i in sorted(ids):
            fr = self.s.tracks().get(i)
            if not fr:
                lines.append(f"track {i}: gone (its masks now belong to another track, or were removed)")
                continue
            if i not in pix:                   # only its mother or daughters changed
                lines.append(f"track {i}: frames {fr[0]}-{fr[-1]}; {kin[i]}")
                continue
            near = [f for f in fr if lo <= f <= hi]
            steps = []
            for f1, f2 in zip(near, near[1:]):
                p1, p2 = self.s.pos(i, f1), self.s.pos(i, f2)
                steps.append((float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) / (f2 - f1), f1, f2))
            gaps = [(x, y) for x, y in self.s.gaps(i) if y >= lo and x <= hi]
            areas = [self.s.pos(i, f)[2] for f in near]
            t = f"track {i}: frames {fr[0]}-{fr[-1]}"
            if near:
                t += f"; around the edit (frames {max(lo, fr[0])}-{min(hi, fr[-1])}) missing " + \
                     (", ".join(f"{x}-{y}" if y > x else str(x) for x, y in gaps) or "none")
                if steps:
                    m = max(steps)
                    t += f", largest step {m[0]:.1f} px/frame ({m[1]}->{m[2]})" + ("  << above the 99% step" if m[0] > self.step["p99"] else "")
                t += f", area {min(areas)}-{max(areas)} px"
            if i in kin:
                t += f"; {kin[i]}"
            lines.append(t)
        return "Tracks changed: " + ("; ".join(lines) if lines else "none") + \
            ("".join("\n" + x for x in self._split_report(c)) if self.version >= 3 else "")

    def _split_report(self, c):
        """Harness v3 (2026-11-27). For every split of the last commit: the two parts as they stand after the whole commit, and
        how far each moves to its track's mask in the frame before and in the frame after, as assigned and with the
        two parts exchanged. A merge often hides an exchange of numbers (the tracker gives the merged mask's track to
        the other cell when the two come apart), so a split can be right on one side of the merge and crossed on the
        other; this puts both sides in front of the model. Facts only, no verdict."""
        out = []
        for o in c["ops"]:
            if o["op"] != "split":
                continue
            f, p = o["f0"], o["part"]
            lab = self.s.labels(f)[o["y0"]:o["y0"] + p.shape[0], o["x0"]:o["x0"] + p.shape[1]]
            ids = []
            for k in (1, 2):
                v = lab[p == k]
                v = v[v > 0]
                ids.append(int(np.bincount(v).argmax()) if v.size else None)
            if None in ids or ids[0] == ids[1]:
                continue
            a, b = ids
            pa, pb = self.s.pos(a, f), self.s.pos(b, f)
            d = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]))
            t = f"split in frame {f}: track {a} at ({pa[0]:.0f},{pa[1]:.0f}), track {b} at ({pb[0]:.0f},{pb[1]:.0f})"
            for g in (f - 1, f + 1):
                qa, qb = self.s.pos(a, g), self.s.pos(b, g)
                if qa and qb:
                    t += (f"; to frame {g}: as assigned {a} {d(pa, qa):.1f} px + {b} {d(pb, qb):.1f} px, "
                          f"exchanged {d(pa, qb):.1f} + {d(pb, qa):.1f} px")
                else:
                    t += f"; frame {g}: " + " and ".join(f"no mask of track {i}" for i, q in ((a, qa), (b, qb)) if not q)
            out.append(t)
        return out

    def t_finish(self, a):
        dec = str(a.get("decision", "")).strip().lower()
        if dec not in ("corrected", "no_error", "unresolved"):
            raise ValueError("decision must be corrected, no_error or unresolved")
        if dec == "corrected" and not self.s.version:
            raise ValueError("decision is corrected but no edit is committed (the tracking is still v0): commit the repair with "
                             "apply_edit, or finish with no_error or unresolved")
        if dec != "corrected" and self.s.version:
            raise ValueError(f"edits are committed (tracking v{self.s.version}): finish with corrected, or take them back with "
                             f"apply_edit undo first")
        try:
            conf = float(a.get("confidence"))
        except Exception:
            conf = None
        self.finished = {"decision": dec, "confidence": conf, "summary": str(a.get("summary", ""))}
        return "Episode ended.", []
