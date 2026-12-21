"""The tracking an episode works on: the tracker's label images of the card's sequence plus a log of committed
edits. Nothing of the tracker on disk is changed; labels(f) replays the log on the frame.

Edits are committed in batches (one apply_edit call = one transaction: all of it or none), each batch is a version,
and undo() takes the last one back. Every edit is checked first and fails with a message that says what to do.

With live_dir, the starting tracking is the tracker's with the frames in live_dir (man_seg###.tif) in place of its
own: the whole-well run (scripts/run/agentic_compose.py) keeps there the frames earlier episodes changed. bake()
writes the committed edits there and empties the log, so the next episode starts again at v0 and cannot undo
another's edits.

Divisions (2026-11-26; only for a card whose cells divide, human.divides). A division is not in the label images: it
is a table {daughter track: mother track}, `parent`, that starts as the tracker's own (TRA/man_track.txt, or
live_dir/parents.json in a whole-well run), is part of every version (undo takes it back, bake() writes it) and is
edited with set_parent and clear_parent. The other edits carry it along: what a track is the daughter of belongs to
its start, its daughters belong to its end (link_tracks, unlink, swap_identities, merge_detections say how). A commit
is refused while some mother does not end before her daughter starts, so that a division is never left half said
(a mother linked on into one daughter while the other is still called her daughter). On a card whose cells do not
divide the table is empty and the two edits do not exist.

Scope of the lineage (2026-11-27, after round six): with `scope` = the case's frames and `scope_tracks` = its flagged
tracks (Env sets both), a commit that takes away or adds a daughter link is refused (by clear_parent, set_parent, or a
merge or delete that removes the daughter) unless the daughter starts in those frames or the daughter or her mother is
a flagged track. One episode repairs the flagged event; a division at another time is
judged in its own case. Round six's students turned one wrong "false division" into a rewrite of every later
generation (clear_parent + merge_detections down the lineage, 25-34 new errors from one CTC02 case).

Far merges (2026-12-08): merge_detections is refused when, in a frame of its range in which two or more of its tracks
have a mask, those masks are more than half a cell diameter apart (_pieces_touch). Before, it only asked for masks in
the range, and an episode that saw two cells side by side in a few frames gave them one number for the rest of the
movie (hang_sample45 j4_A5: tracks 23 and 217 over 400 frames, up to 236 px apart). Why half a diameter (j4_A5, 186
merges of two rounds): 166 have the masks under half a diameter apart and all but one of these last under 10 frames,
a short track beside a longer one whose mask covers both before and after (a piece of the cell, or two cells the
segmenter draws as one); 20 are further apart, and 14 of the 15 merges of 10 frames or more are among them. Stricter
rules were tried the same day and are wrong: with no gap allowed, and with a quarter of a diameter, 13 of 22 episodes
whose merge was refused deleted the short track's masks instead (47 masks), among them pieces of cells (j18_A1 tracks
154 and 161, 3 px apart in one frame). Refused on a long merge, the episodes split the mask that covered both cells
and kept two tracks, which is the repair.
"""
import json
import numpy as np, tifffile
from pathlib import Path
from scipy import ndimage

from .. import config as cfg
from .. import render as R
from ..data import frame_stats, stats
from ..eval.taxonomy import parents as _man_track_parents


class EditError(ValueError):
    pass


class State:
    def __init__(self, card=None, live_dir=None, fs=None, parent=None):
        """fs, parent: the frame stats and the division table of the tracking in live_dir, when the caller has them
        (the parallel whole-well run hands an episode its snapshot's), so that the live frames are not read again."""
        self.card = card or cfg.card()
        self.n = self.card.n_frames
        self.H, self.W = self.card.measured["image_shape"]
        self.live = Path(live_dir) if live_dir else None
        self._base, self._img, self._tracks = {}, {}, None
        if fs is not None:
            self.fs = {f: {i: list(v) for i, v in fs[f].items()} for f in range(self.n)}
            if self.live:
                self.live.mkdir(parents=True, exist_ok=True)
        else:
            fs = frame_stats(self.card.data_dir, self.card.sequence, self.n, self.card.workspace / "frame_stats_cache.json")
            self.fs = {f: {i: list(v) for i, v in fs.get(f, {}).items()} for f in range(self.n)}   # frame -> {id: [cy, cx, area]}
            if self.live:
                self.live.mkdir(parents=True, exist_ok=True)
                for f in self.live_frames():
                    self.fs[f] = {i: [float(p[0]), float(p[1]), a] for i, (p, a) in stats(self.base(f)).items()}
        self.next_id = max((i for d in self.fs.values() for i in d), default=0) + 1
        self.first_new = self.next_id
        self.commits = []          # [{"ops": [...], "old_fs": {f: dict}, "next_id": before, "log": [text], "parent": before}]
        self.temp = {}             # "m1" -> {"frames": {f: (y0, x0, bool mask)}, "score": {f: s}}
        self.divides = bool(self.card.human.get("divides"))
        self.scope = None          # (first, last) frame of the case: lineage changes only for daughters starting there ...
        self.scope_tracks = set()  # ... or for divisions of these tracks (the case's flagged tracks), as mother or daughter
        self.parent0 = _man_track_parents(self.card.gt() / "TRA" / "man_track.txt") if self.divides else {}   # the tracker's
        self.parent = dict(self.parent0)                 # {daughter track: mother track} of the current tracking
        if parent is not None:
            self.parent = {int(d): int(m) for d, m in parent.items()} if self.divides else {}
        elif self.divides and self.live and (self.live / "parents.json").exists():
            self.parent = {int(d): int(m) for d, m in json.loads((self.live / "parents.json").read_text()).items()}
        tr = self.tracks()         # only links that hold in the tracking as it is: both tracks there, mother ends first
        self.parent = {d: m for d, m in self.parent.items() if d in tr and m in tr and tr[m][-1] < tr[d][0]}

    # ---- reading

    @property
    def version(self):
        return len(self.commits)

    def tracker(self, f):
        """The tracker's own label image of frame f (never the live one)."""
        return tifffile.imread(self.card.gt() / "SEG" / f"man_seg{f:03d}.tif").astype(np.int32)

    def live_frames(self):
        return sorted(int(p.stem[7:]) for p in self.live.glob("man_seg*.tif")) if self.live else []

    def base(self, f):
        """Label image of frame f before this episode's edits."""
        if f not in self._base:
            if len(self._base) > 96:
                self._base.pop(next(iter(self._base)))
            p = self.live / f"man_seg{f:03d}.tif" if self.live else None
            self._base[f] = tifffile.imread(p).astype(np.int32) if p and p.exists() else self.tracker(f)
        return self._base[f]

    def bake(self):
        """Write the frames the committed edits changed to live_dir and start a new log (v0) on them -> the frames."""
        if not self.live:
            raise RuntimeError("bake needs a State with live_dir")
        frames = self.changed_frames()
        for f in frames:
            lab = self.labels(f)
            assert lab.max() < 2**16, "track ids beyond uint16"
            tmp = self.live / f".man_seg{f:03d}.tif"
            tifffile.imwrite(tmp, lab.astype(np.uint16), compression="zlib")
            tmp.replace(self.live / f"man_seg{f:03d}.tif")
            self._base.pop(f, None)
        if self.divides:
            tmp = self.live / ".parents.json"
            tmp.write_text(json.dumps({str(d): m for d, m in sorted(self.parent.items())}))
            tmp.replace(self.live / "parents.json")
        self.commits, self.temp, self._tracks = [], {}, None
        return frames

    def image(self, f):
        if f not in self._img:
            if len(self._img) > 96:
                self._img.pop(next(iter(self._img)))
            self._img[f] = R._read_2d(R.resolve_frame(self.card.images_dir, "t", f))
        return self._img[f]

    def labels(self, f):
        """Label image of frame f with every committed edit applied."""
        a = self.base(f)
        ops = [o for c in self.commits for o in c["ops"] if o["f0"] <= f <= o["f1"]]
        if not ops:
            return a
        a = a.copy()
        for o in ops:
            _apply(o, a)
        return a

    def changed_frames(self):
        return sorted({f for c in self.commits for f in c["old_fs"]})

    def tracks(self):
        """{id: sorted frames}"""
        if self._tracks is None:
            t = {}
            for f in range(self.n):
                for i in self.fs[f]:
                    t.setdefault(i, []).append(f)
            self._tracks = t
        return self._tracks

    def frames_of(self, i):
        fr = self.tracks().get(int(i))
        if not fr:
            raise EditError(f"track {i} does not exist in the current tracking")
        return fr

    def pos(self, i, f):
        """(x, y, area) of track i in frame f, or None."""
        v = self.fs[f].get(int(i)) if 0 <= f < self.n else None
        return (v[1], v[0], v[2]) if v else None

    def gaps(self, i):
        fr = self.frames_of(i)
        return [(a + 1, b - 1) for a, b in zip(fr, fr[1:]) if b > a + 1]

    def kids(self, m):
        """The daughters of track m in the current tracking, sorted."""
        return sorted(d for d, p in self.parent.items() if p == int(m))

    def near(self, f, x, y, radius, skip=()):
        """[(distance, id)] of detections in frame f within radius of (x, y), nearest first."""
        out = [(float(np.hypot(v[1] - x, v[0] - y)), i) for i, v in self.fs[f].items() if i not in skip]
        return sorted(o for o in out if o[0] <= radius)

    # ---- temporary masks (run_sam)

    def add_temp(self, frames, scores):
        name = f"m{len(self.temp) + 1}"
        self.temp[name] = {"frames": frames, "score": scores}
        return name

    def temp_mask(self, name, f):
        t = self.temp.get(str(name))
        if t is None:
            raise EditError(f"no temporary mask {name!r}; run_sam returns their ids (have: {', '.join(self.temp) or 'none'})")
        if f not in t["frames"]:
            raise EditError(f"temporary mask {name} has no mask in frame {f} (it has frames {sorted(t['frames'])})")
        y0, x0, m = t["frames"][f]
        full = np.zeros((self.H, self.W), bool)
        full[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
        return full

    # ---- committing

    def commit(self, edits):
        """Apply a list of edit dicts as one transaction -> list of result lines. Raises EditError (nothing applied)."""
        if not edits:
            raise EditError("edits is empty")
        c = {"ops": [], "old_fs": {}, "next_id": self.next_id, "log": [], "parent": dict(self.parent)}
        if self.divides:
            tr = self.tracks()
            c["start"] = {d: tr[d][0] for d in self.parent if d in tr}     # where each daughter started before the edits
        self.commits.append(c)
        try:
            for k, e in enumerate(edits):
                try:
                    c["log"].append(self._edit(c, dict(e)))
                except EditError as ex:
                    raise EditError(f"edit {k + 1} ({e.get('operation')}): {ex}. Nothing was applied.") from None
            if self.divides:
                c["log"] += self._settle_kin(c)
        except EditError:
            self._rollback()
            raise
        self._tracks = None
        return c["log"]

    def _settle_kin(self, c):
        """The parent table after a commit's edits -> lines for its log. Links of tracks that are gone go with them;
        a mother that does not end before her daughter starts refuses the commit (EditError)."""
        self._tracks = None
        tr, out = self.tracks(), []
        for d, m in sorted(self.parent.items()):
            if d not in tr:
                del self.parent[d]
                out.append(f"track {d} is gone, and with it its link as a daughter of track {m}")
            elif m not in tr:
                del self.parent[d]
                out.append(f"track {m} is gone: track {d} has no mother now")
        self._check_scope(c, tr)
        for d, m in sorted(self.parent.items()):
            if tr[m][-1] >= tr[d][0]:
                if not self._in_scope(c["start"].get(d, tr[d][0]), d, c["parent"].get(d, m)):   # the division as it was
                    raise EditError(
                        f"after these edits track {m} has masks up to frame {tr[m][-1]}, past frame {tr[d][0]} where its daughter "
                        f"track {d} starts, and that division is not this case's: outside its frames ({self.scope[0]}-{self.scope[1]}) and not one of "
                        f"its flagged tracks ({self._flagged()}). "
                        f"Keep the edits on track {m} before frame {tr[d][0]} and "
                        f"leave that lineage as it is. Nothing was applied.")
                raise EditError(
                    f"after these edits track {d} (starts in frame {tr[d][0]}) would still be a daughter of track {m}, which now has "
                    f"masks up to frame {tr[m][-1]}: a mother ends before her daughters start. Say in the same apply_edit what "
                    f"track {d} is: clear_parent if it is no daughter of track {m}, link_tracks if it is another track going on, "
                    f"delete_detection if it is not a cell; or, if the cell does divide, cut track {m} at the first frame of the "
                    f"two cells (unlink) and make the part after the cut a daughter (set_parent). Nothing was applied.")
        before = c["parent"]
        mothers = {m for d, m in self.parent.items() if before.get(d) != m} | \
                  {m for d, m in before.items() if self.parent.get(d) != m and m in tr}
        for m in sorted(mothers):
            k = self.kids(m)
            if len(k) == 1:
                out.append(f"note: track {m} has one daughter only (track {k[0]}); a cell that divides has two. If track {k[0]} is "
                           f"the same cell going on, link_tracks says so; if the other daughter is another track, set its parent too")
        return out

    def _in_scope(self, f, d=None, m=None):
        return (self.scope is None or self.scope[0] <= f <= self.scope[1] + 1     # +1: daughters start after a mother's last frame
                or d in self.scope_tracks or m in self.scope_tracks)

    def _flagged(self):
        return ", ".join(map(str, sorted(self.scope_tracks))) or "none"

    def _check_scope(self, c, tr):
        """Refuse (EditError) a commit that takes away or adds a daughter link outside the case's frames."""
        if self.scope is None:
            return
        before = c["parent"]
        for d, m in sorted(before.items()):
            f = c["start"].get(d)
            if d not in self.parent and f is not None and not self._in_scope(f, d, m):
                how = "is gone (its masks merged into another track or deleted)" if d not in tr else "would no longer be her daughter"
                raise EditError(
                    f"these edits take away the division of track {m} at frame {f}: track {d} {how}. That division is not this "
                    f"case's: outside its frames ({self.scope[0]}-{self.scope[1]}) and not one of its flagged tracks "
                    f"({self._flagged()}); a division elsewhere is judged in its own case. Leave that lineage as the tracker has it: no clear_parent there, and no merge or delete that "
                    f"removes a daughter there. Nothing was applied.")
        for d, m in sorted(self.parent.items()):
            if d not in before and not self._in_scope(tr[d][0], d, m):
                raise EditError(
                    f"these edits make track {d} (starts in frame {tr[d][0]}) a daughter of track {m}, a division that is not this "
                    f"case's: outside its frames ({self.scope[0]}-{self.scope[1]}) and not one of its flagged tracks "
                    f"({self._flagged()}); a division elsewhere is judged in its own case. Nothing was applied.")

    def undo(self):
        if not self.commits:
            raise EditError("nothing to undo: the tracking is the tracker's (v0)")
        log = self.commits[-1]["log"]
        self._rollback()
        return log

    def _rollback(self):
        c = self.commits.pop()
        for f, d in c["old_fs"].items():
            self.fs[f] = d
        self.next_id = c["next_id"]
        self.parent = c["parent"]
        self._tracks = None

    def _touch(self, c, f):
        if f not in c["old_fs"]:
            c["old_fs"][f] = {i: list(v) for i, v in self.fs[f].items()}

    def _push(self, c, op):
        """Add a pixel op to the commit and bring fs up to date for its frames."""
        c["ops"].append(op)
        self._tracks = None
        for f in range(op["f0"], op["f1"] + 1):
            d = self.fs[f]
            if op["op"] == "relabel":
                if op["old"] not in d:
                    continue
                self._touch(c, f)
                o = d.pop(op["old"])
                if op["new"] in d:
                    n = d[op["new"]]
                    a = o[2] + n[2]
                    d[op["new"]] = [(o[0] * o[2] + n[0] * n[2]) / a, (o[1] * o[2] + n[1] * n[2]) / a, a]
                else:
                    d[op["new"]] = o
            elif op["op"] == "delete":
                if op["id"] in d:
                    self._touch(c, f)
                    d.pop(op["id"])
            else:
                self._touch(c, f)
                self.fs[f] = {i: [float(p[0]), float(p[1]), a] for i, (p, a) in stats(self.labels(f)).items()}

    def _pieces_touch(self, ids, f0, f1):
        """Refuse (EditError) a merge of tracks whose masks are far apart in some frame of f0-f1. Far = more than `tol`
        px between the nearest pixels, tol = half the card's cell diameter (at least 2). The rule is for two cells that
        go their own ways, not for masks a few px apart: those are pieces of one cell, or a pair the segmenter draws
        as one in the frames around, and an episode whose merge of such masks was refused deleted one of them (see the
        module's note). Frames are checked in order up to the first that fails; the message says where the masks lie
        together, where they stop, and how far apart they get (from the frame stats, no more frames are read)."""
        tol = max(2, round(0.5 * float(self.card.measured.get("diameter_px") or 0)))
        ok = []                                     # frames before the failing one in which two or more have a mask
        for f in range(f0, f1 + 1):
            here = [i for i in ids if i in self.fs[f]]
            if len(here) < 2:
                continue
            lab = self.labels(f)
            ys, xs = np.nonzero(np.isin(lab, here))
            sub = lab[max(ys.min() - tol, 0):ys.max() + tol + 1, max(xs.min() - tol, 0):xs.max() + tol + 1]
            gap = {}                                # (a, b) -> px between the nearest pixels of their masks
            for n, a in enumerate(here):
                d = ndimage.distance_transform_edt(sub != a)
                for b in here[n + 1:]:
                    gap[a, b] = gap[b, a] = float(d[sub == b].min())
            group = {here[0]}                       # the tracks that hang together with the first, through one another too
            while True:
                more = {b for b in here if b not in group and any(gap[a, b] <= tol for a in group)}
                if not more:
                    break
                group |= more
            b = next((i for i in here if i not in group), None)
            if b is None:
                ok.append(f)
                continue
            a = min(group, key=lambda i: gap[i, b])
            dist = {g: float(np.hypot(self.fs[g][a][0] - self.fs[g][b][0], self.fs[g][a][1] - self.fs[g][b][1]))
                    for g in range(f, f1 + 1) if a in self.fs[g] and b in self.fs[g]}
            far = max(dist, key=dist.get)
            t = [g for g in ok if a in self.fs[g] and b in self.fs[g]]
            raise EditError(
                f"the masks of track {a} and track {b} are {gap[a, b]:.0f} px apart in frame {f}"
                + (f" (they lie together in frame{'s' * (len(t) > 1)} {t[0]}" + (f"-{t[-1]}" if len(t) > 1 else "") + ")" if t else "")
                + (f", and their centres are {dist[far]:.0f} px apart in frame {far}" if far != f and dist[far] > dist[f] + 1 else "")
                + ". Pieces of one cell lie together in every frame, and masks that are apart or move apart are two cells. "
                  "merge_detections joins only masks that lie together: give only the frames in which they are pieces of "
                  "one cell, or none. Two cells keep two tracks and both masks stay (no delete_detection for a mask that "
                  "is on a cell). If a mask in other frames covers both cells, that mask is what is wrong (split_detection)")

    def _new_id(self):
        self.next_id += 1
        return self.next_id - 1

    def _frame(self, e, key="frame"):
        if e.get(key) is None:
            raise EditError(f"{key} is required")
        f = int(e[key])
        if not 0 <= f < self.n:
            raise EditError(f"{key} {f} is outside the movie (0..{self.n - 1})")
        return f

    def _track(self, e, key):
        if e.get(key) is None:
            raise EditError(f"{key} is required")
        i = int(e[key])
        self.frames_of(i)
        return i

    def _edit(self, c, e):
        op = e.get("operation")
        last = self.n - 1
        if op == "link_tracks":
            s, t = self._track(e, "source_track"), self._track(e, "target_track")
            if s == t:
                raise EditError("source_track and target_track are the same track")
            fs_, ft = self.frames_of(s), self.frames_of(t)
            if ft[0] <= fs_[-1]:
                raise EditError(f"track {s} still has masks up to frame {fs_[-1]} and track {t} starts at frame {ft[0]}: a link needs "
                                f"the source to end before the target starts. Cut one of them first with unlink(track_id, frame), "
                                f"or exchange two crossing tracks with swap_identities")
            if self.parent.get(t) not in (None, s):
                raise EditError(f"track {t} is a daughter of track {self.parent[t]} in the current tracking, and a daughter is a new "
                                f"cell, not another track going on. If that division is wrong, put clear_parent with track_id {t} "
                                f"before this link in the same list")
            a, b = self.pos(s, fs_[-1]), self.pos(t, ft[0])
            self._push(c, {"op": "relabel", "old": t, "new": s, "f0": ft[0], "f1": last})
            kin = ""
            if self.parent.pop(t, None) is not None:       # a daughter of s: one cell going on, not a division
                kin += f"; track {t} was a daughter of track {s}: that link is replaced, it is the same cell going on"
            moved = self.kids(t)
            for d in moved:                                 # t's daughters hang on its end, which is s's end now
                self.parent[d] = s
            if moved:
                kin += f"; the daughter{'s' * (len(moved) > 1)} of track {t} ({', '.join(map(str, moved))}) are now daughters of track {s}"
            gap = ft[0] - fs_[-1] - 1
            return (f"linked: track {t} (frames {ft[0]}-{ft[-1]}) is now part of track {s}; jump {np.hypot(a[0] - b[0], a[1] - b[1]):.1f} px "
                    f"from frame {fs_[-1]} to {ft[0]}" + (f"; track {s} has no mask in frame{'s' * (gap > 1)} {fs_[-1] + 1}{f'-{ft[0] - 1}' if gap > 1 else ''} in between" if gap else "") + kin)
        if op == "unlink":
            i, f = self._track(e, "track_id"), self._frame(e)
            fr = self.frames_of(i)
            if not (fr[0] < f <= fr[-1]) or f not in fr:
                raise EditError(f"track {i} spans frames {fr[0]}-{fr[-1]}; frame must be a frame after its first where it has a mask "
                                f"(the first frame of the part that gets a new id)")
            new = self._new_id()
            self._push(c, {"op": "relabel", "old": i, "new": new, "f0": f, "f1": last})
            moved = self.kids(i)
            for d in moved:                                 # the daughters hang on the end, which the new track has
                self.parent[d] = new
            return (f"unlinked: track {i} now ends at frame {max(x for x in fr if x < f)}; its masks from frame {f} on are the new track {new}"
                    + (f"; its daughter{'s' * (len(moved) > 1)} ({', '.join(map(str, moved))}) are now daughters of track {new}" if moved else ""))
        if op == "swap_identities":
            a, b, f = self._track(e, "track_a"), self._track(e, "track_b"), self._frame(e)
            if a == b:
                raise EditError("track_a and track_b are the same track")
            fa, fb = [x for x in self.frames_of(a) if x >= f], [x for x in self.frames_of(b) if x >= f]
            if not fa and not fb:
                raise EditError(f"neither track has a mask from frame {f} on")
            tmp = -1
            for old, new in ((a, tmp), (b, a), (tmp, b)):
                self._push(c, {"op": "relabel", "old": old, "new": new, "f0": f, "f1": last})
            ka, kb = (self.kids(a) if fa else []), (self.kids(b) if fb else [])     # daughters go with the ends
            for d in ka:
                self.parent[d] = b
            for d in kb:
                self.parent[d] = a
            kin = "".join(f"; the daughter{'s' * (len(k) > 1)} of track {x} ({', '.join(map(str, k))}) are now daughters of track {y}"
                          for x, y, k in ((a, b, ka), (b, a, kb)) if k)
            return f"swapped: from frame {f} on, the masks of track {a} are track {b} and those of track {b} are track {a}" + kin
        if op == "delete_detection":
            i = self._track(e, "track_id")
            f0 = self._frame(e, "start_frame" if e.get("start_frame") is not None else "frame")
            f1 = self._frame(e, "end_frame") if e.get("end_frame") is not None else f0
            hit = [f for f in self.frames_of(i) if f0 <= f <= f1]
            if not hit:
                raise EditError(f"track {i} has no mask in frames {f0}-{f1} (it spans {self.frames_of(i)[0]}-{self.frames_of(i)[-1]})")
            self._push(c, {"op": "delete", "id": i, "f0": f0, "f1": f1})
            return f"deleted: {len(hit)} mask(s) of track {i} in frames {hit[0]}-{hit[-1]}"
        if op in ("add_detection", "replace_mask"):
            f = self._frame(e)
            if e.get("mask_id") is None:      # a mask comes from run_sam only (the disk option went on 2026-11-25)
                raise EditError("give mask_id: a temporary mask of run_sam that has a mask in this frame")
            m = self.temp_mask(e["mask_id"], f)
            src = f"temporary mask {e['mask_id']}"
            if not m.any():
                raise EditError("the mask is empty")
            lab = self.labels(f)
            if op == "replace_mask":
                i = self._track(e, "track_id")
                if i not in self.fs[f]:
                    raise EditError(f"track {i} has no mask in frame {f} to replace; use add_detection with track_id {i}")
                over = [i] + [int(v) for v in e.get("absorb") or []]
            else:
                i = int(e["track_id"]) if e.get("track_id") is not None else None
                if i is not None:
                    self.frames_of(i)
                    if i in self.fs[f]:
                        raise EditError(f"track {i} already has a mask in frame {f}; use replace_mask to redraw it")
                else:
                    i = self._new_id()
                over = []
            free = m & ((lab == 0) | np.isin(lab, over))
            if free.sum() < 0.3 * m.sum():
                ids, n = np.unique(lab[m & ~free], return_counts=True)
                on = ", ".join(f"track {a} ({100 * b / m.sum():.0f}%)" for a, b in zip(ids.tolist(), n.tolist()))
                raise EditError(f"{100 * (1 - free.sum() / m.sum()):.0f}% of the mask lies on existing detections ({on}): there is "
                                f"already a mask on this cell. Relabel that track (link_tracks / swap_identities), redraw it "
                                f"(replace_mask), or divide it (split_detection) instead")
            ys, xs = np.nonzero(m)
            y0, x0 = int(ys.min()), int(xs.min())
            self._push(c, {"op": "paint", "f0": f, "f1": f, "y0": y0, "x0": x0, "mask": m[y0:ys.max() + 1, x0:xs.max() + 1].copy(),
                           "id": i, "over": over, "clear": op == "replace_mask"})
            p = self.pos(i, f)
            return (f"{'replaced the mask of' if op == 'replace_mask' else 'added a detection to'} track {i} in frame {f} from {src}: "
                    f"{p[2]} px at ({p[0]:.0f},{p[1]:.0f})")
        if op == "merge_detections":
            ids = [int(v) for v in e.get("track_ids") or []]
            if len(ids) < 2 or len(set(ids)) < len(ids):
                raise EditError("track_ids needs two or more different tracks; the first one keeps its id")
            for i in ids:
                self.frames_of(i)
            f0 = self._frame(e, "start_frame" if e.get("start_frame") is not None else "frame")
            f1 = self._frame(e, "end_frame") if e.get("end_frame") is not None else f0
            self._pieces_touch(ids, f0, f1)
            keep, n, kin = ids[0], 0, ""
            for o in ids[1:]:
                hit = [f for f in self.frames_of(o) if f0 <= f <= f1]
                if not hit:
                    raise EditError(f"track {o} has no mask in frames {f0}-{f1}")
                n += len(hit)
                self._push(c, {"op": "relabel", "old": o, "new": keep, "f0": f0, "f1": f1})
                if self.parent and o not in self.tracks():      # a piece that is gone whole: its kin is the cell's
                    for d in self.kids(o):
                        self.parent[d] = keep
                    m = self.parent.pop(o, None)
                    if m is not None and keep not in self.parent and m in self.tracks() and self.frames_of(m)[-1] < self.frames_of(keep)[0]:
                        self.parent[keep] = m
                        kin += f"; track {o} was a daughter of track {m}, so track {keep} is now"
            return f"merged: in frames {f0}-{f1}, {n} mask(s) of track(s) {', '.join(map(str, ids[1:]))} are now part of track {keep} (one cell in pieces)" + kin
        if op == "split_detection":
            i, f = self._track(e, "track_id"), self._frame(e)
            if i not in self.fs[f]:
                raise EditError(f"track {i} has no mask in frame {f}")
            pts = e.get("points") or []
            if len(pts) != 2:
                raise EditError("points must be two [x, y] positions, one in each of the two cells the mask covers")
            lab = self.labels(f)
            m = lab == i
            ys, xs = np.nonzero(m)
            d = [np.hypot(ys - float(p[1]), xs - float(p[0])) for p in pts]
            first = d[0] <= d[1]
            if first.sum() < 4 or (~first).sum() < 4:
                raise EditError(f"the two points do not divide the mask of track {i} (it lies around ({xs.mean():.0f},{ys.mean():.0f}), "
                                f"x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}): put one point in each cell")
            asg = list(e.get("assign") or [None, None]) + [None, None]
            for k, v in enumerate(asg[:2]):         # a made-up number (99999 for "new") became a track id beyond the uint16 frames
                if v is not None and int(v) not in self.tracks():
                    raise EditError(f"assign names track {int(v)}, which does not exist in the current tracking: give an existing "
                                    f"track, or null for {'the track of the mask itself' if k == 0 else 'a new track'}")
            ida = i if asg[0] is None else int(asg[0])
            idb = self._new_id() if asg[1] is None else int(asg[1])
            for j in (ida, idb):
                if j != i and j in self.fs[f]:
                    raise EditError(f"track {j} already has a mask in frame {f}, so a part cannot become track {j}")
            if ida == idb:
                raise EditError("the two parts need different tracks")
            part = np.zeros(m.shape, np.int8)
            part[ys[first], xs[first]] = 1
            part[ys[~first], xs[~first]] = 2
            y0, x0 = int(ys.min()), int(xs.min())
            self._push(c, {"op": "split", "f0": f, "f1": f, "y0": y0, "x0": x0, "part": part[y0:ys.max() + 1, x0:xs.max() + 1].copy(),
                           "id": i, "ids": [ida, idb]})
            pa, pb = self.pos(ida, f), self.pos(idb, f)
            return (f"split the mask of track {i} in frame {f}: track {ida} {pa[2]} px at ({pa[0]:.0f},{pa[1]:.0f}), "
                    f"track {idb} {pb[2]} px at ({pb[0]:.0f},{pb[1]:.0f})")
        if self.divides and op == "set_parent":
            d, m = self._track(e, "track_id"), self._track(e, "parent_track")
            if d == m:
                raise EditError("track_id and parent_track are the same track")
            fd, fm = self.frames_of(d), self.frames_of(m)
            if fm[-1] >= fd[0]:
                raise EditError(f"track {m} has masks up to frame {fm[-1]} and track {d} starts in frame {fd[0]}: a mother ends before "
                                f"her daughter starts. If the cell divides while its number runs on, cut it first with unlink "
                                f"(track_id {m}, frame = the first frame of the two cells): the part after the cut gets a new "
                                f"number and can be made a daughter")
            old = self.parent.get(d)
            if old == m:
                return f"parent unchanged: track {d} already is a daughter of track {m}"
            self.parent[d] = m
            a, b = self.pos(m, fm[-1]), self.pos(d, fd[0])
            gap = fd[0] - fm[-1] - 1
            return (f"parent set: track {d} (starts in frame {fd[0]}) is a daughter of track {m} (ends in frame {fm[-1]}), "
                    f"{np.hypot(a[0] - b[0], a[1] - b[1]):.1f} px from where the mother ends"
                    + (f", {gap} frame{'s' * (gap > 1)} without a mask in between" if gap else "")
                    + (f"; before, it was a daughter of track {old}" if old is not None else "")
                    + f"; track {m} has daughter{'s' * (len(self.kids(m)) > 1)} {', '.join(map(str, self.kids(m)))}")
        if self.divides and op == "clear_parent":
            d = self._track(e, "track_id")
            m = self.parent.pop(d, None)
            if m is None:
                raise EditError(f"track {d} is not a daughter of any track in the current tracking")
            left = self.kids(m)
            return (f"parent cleared: track {d} is no longer a daughter of track {m}; track {m} "
                    + (f"still has daughter{'s' * (len(left) > 1)} {', '.join(map(str, left))}" if left else "has no daughters now"))
        raise EditError(f"unknown operation {op!r}; operations: link_tracks, unlink, swap_identities, delete_detection, "
                        f"add_detection, replace_mask, merge_detections, split_detection, "
                        + ("set_parent, clear_parent, " if self.divides else "") + "undo")


def _apply(o, a):
    k = o["op"]
    if k == "relabel":
        a[a == o["old"]] = o["new"]
    elif k == "delete":
        a[a == o["id"]] = 0
    elif k == "paint":
        m = o["mask"]
        sub = a[o["y0"]:o["y0"] + m.shape[0], o["x0"]:o["x0"] + m.shape[1]]
        free = m & ((sub == 0) | np.isin(sub, o["over"]))
        if o["clear"]:
            a[a == o["id"]] = 0
        for v in o["over"]:
            if v != o["id"]:       # an absorbed fragment goes whole when the new mask covers at least half of it
                whole = a == v
                if whole.any() and (sub[m] == v).sum() >= 0.5 * whole.sum():
                    a[whole] = 0
        sub[free] = o["id"]
    elif k == "split":
        p = o["part"]
        sub = a[o["y0"]:o["y0"] + p.shape[0], o["x0"]:o["x0"] + p.shape[1]]
        own = sub == o["id"]
        sub[own & (p == 1)] = o["ids"][0]
        sub[own & (p == 2)] = o["ids"][1]


def largest(m):
    lab, n = ndimage.label(m)
    if n < 2:
        return m
    return lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
