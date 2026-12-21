"""Upper bound of a track-level harness (2026-11-06): per alarm, the perfect answer about the flagged track and its
partner, applied to the whole field and counted by cause (harness.eval.taxonomy). Compared with the token grammar's
upper bound (harness.eval.teach answers, composed by harness.merge) on the same alarms.

A job is one alarm (track k at frame t; partner p when the screen names one). Its cells are the reference cells that
k's or p's masks overlap within a frame of their endpoint (with --near also the reference cells near the alarm that are
not cleanly tracked around it, which is no longer track-level). Each such cell r is painted over a span with one identity, using only what an answer could say with
the token grammar's primitives:
  clean      the tracker mask that is r's only partner (whole mask, outline unchanged)
  split      the union of r's tracker partners (fragments joined)
  merge      r's share of the shared mask, nearest seed among the reference centroids of the cells under it
  miss       a disk of apply.missed_disk_radius at r's reference centroid, on background only
Identity: r keeps the tracker id it has at the span's first frame (else the one at its last frame, else a new id);
another tracker track that carries r at the span's last frame is renamed to it from there on (a link). Masks of k or p
with no reference partner (artifacts) are removed: around the alarm (local) or over the whole track (whole).
Spans:
  local  from the alarm outwards while r is not cleanly tracked, plus the first clean frame on each side
  whole  r's whole life (a job that follows the track from start to end)
  all    every reference cell over its whole life, no alarms: checks the painter (should leave almost nothing)

  python scripts/eval/track_oracle.py --card cards/complexeye/01_A1c.yaml --events work/runs/<event set>/sample.json \
      --alarms work/wells/01_A1c/anchors_endpoint10.json --modes local whole all --out result.json
"""
import argparse, json, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import config as cfg
from harness.eval import taxonomy as tx


def load(card):
    ref_dir, trk_dir = card.gt(card.reference) / "SEG", card.gt() / "SEG"
    n = len(list(ref_dir.glob("man_seg*.tif")))
    rd = lambda d, f: tifffile.imread(d / f"man_seg{f:03d}.tif")
    with ThreadPoolExecutor(16) as ex:
        trk = list(ex.map(lambda f: rd(trk_dir, f), range(n)))
        ref = list(ex.map(lambda f: rd(ref_dir, f), range(n)))
    return trk, ref


def states(trk, ref):
    """Per frame: {r: (state, [tracker partners])}, {t: [ref partners]}, ref objects, tracker objects."""
    out = []
    for a, b in zip(trk, ref):
        ot, orf, t_of, r_of = tx.frame_partners(a, b)
        st = {}
        for r in orf:
            ts = r_of.get(r, [])
            if not ts:
                st[r] = ("miss", [])
            elif len(ts) >= 2:
                st[r] = ("split", ts)
            elif len(t_of[ts[0]]) >= 2:
                st[r] = ("merge", ts)
            else:
                st[r] = ("clean", ts)
        out.append((st, dict(t_of), orf, ot))
    return out


def track_frames(trk_states):
    fr = defaultdict(list)
    for f, (_, _, _, ot) in enumerate(trk_states):
        for t in ot:
            fr[t].append(f)
    return fr


def jobs(alarms, S, n, mode, near_px):
    """-> {r: set of frames to paint}, set of (tracker id, frame) to remove."""
    life = defaultdict(list)
    for f, (st, _, _, _) in enumerate(S):
        for r in st:
            life[r].append(f)
    paint, remove = defaultdict(set), set()
    tfr = track_frames(S)
    if mode == "all":
        for r, fs in life.items():
            paint[r] |= set(fs)
        for t, fs in tfr.items():
            remove |= {(t, f) for f in fs if t not in S[f][1]}
        return paint, remove

    def clean(r, f):
        return 0 <= f < n and r in S[f][0] and S[f][0][r][0] == "clean"

    for a in alarms:
        k, t = int(a["id"]), int(a["t"])
        ev = a.get("evidence", {})
        tracks = {k} | ({int(ev["likely the same cell as track"])} if "likely the same cell as track" in ev else set())
        cells = set()
        for u in tracks:
            fs = tfr.get(u, [])
            ends = {fs[0], fs[-1]} if fs else set()
            near = [f for f in fs if f in ends or abs(f - t) <= 1]
            for f in near:
                for g in (f - 1, f, f + 1):
                    if 0 <= g < n:
                        cells |= set(S[g][1].get(u, []))
            # artifact: the track's frames with no reference partner, the run touching the alarm or all of them
            bad = [f for f in fs if u not in S[f][1]]
            if mode == "whole":
                remove |= {(u, f) for f in bad}
            else:
                bs = set(bad)
                for f0 in (t - 1, t, t + 1):
                    g = f0
                    while g in bs and (u, g) not in remove:
                        remove.add((u, g)); g -= 1
                    g = f0 + 1
                    while g in bs and (u, g) not in remove:
                        remove.add((u, g)); g += 1
        # with near_px: also the reference cells near the alarm that are not cleanly tracked around it (not track-level)
        y, x = a["yx"]
        for f in ((t, t + 1) if near_px else ()):
            if 0 <= f < n:
                for r, o in S[f][2].items():
                    if np.hypot(o[0] - y, o[1] - x) <= near_px and not all(clean(r, g) for g in range(max(t - 2, 0), min(t + 4, n)) if r in S[g][0]):
                        cells.add(r)
        for r in cells:
            fs = life[r]
            if mode == "whole":
                paint[r] |= set(fs)
                continue
            lo, hi = max(fs[0], t - 1), min(fs[-1], t + 1)
            while lo > fs[0] and not clean(r, lo - 1):
                lo -= 1
            while hi < fs[-1] and not clean(r, hi + 1):
                hi += 1
            lo, hi = max(fs[0], lo - 1), min(fs[-1], hi + 1)  # the first clean frame on each side anchors the identity
            paint[r] |= {f for f in range(lo, hi + 1) if r in S[f][0]}
    return paint, remove


def runs(fs):
    return tx._runs(sorted(fs))


def compose(trk, ref, S, paint, remove, disk_r):
    n = len(trk)
    next_id = [int(max(a.max() for a in trk)) + 1]
    def fresh():
        next_id[0] += 1
        return next_id[0] - 1
    # painted stretches start in frame order; identities are resolved going forward, so a stretch takes the id its
    # first tracker track has by then (after earlier renames), and renames: (from frame, tracker id, new id | None)
    starts = defaultdict(list)
    for r, fs in paint.items():
        for lo, hi in runs(fs):
            starts[lo].append((r, lo, hi))
    rmap, by_frame, active = {}, defaultdict(list), defaultdict(list)
    removed = defaultdict(set)
    for u, f in remove:
        removed[f].add(u)
    paint_at = active
    yy, xx = np.ogrid[:trk[0].shape[0], :trk[0].shape[1]]
    out = []
    for f in range(n):
        for u, v in by_frame.get(f, []):
            rmap[u] = v if v is not None else fresh()
        for r, lo, hi in starts.get(f, []):
            st0, st1 = S[lo][0][r], S[hi][0][r]
            first = st0[1][0] if st0[0] == "clean" else None
            last = st1[1][0] if st1[0] == "clean" else None
            rid = rmap.get(first, first) if first is not None else rmap.get(last, last) if last is not None else fresh()
            for g in range(lo, hi + 1):
                active[g].append((r, rid))
            for g in range(lo, hi + 1):               # tracks that carried r inside the stretch and live on elsewhere
                st = S[g][0][r]
                if st[0] == "clean" and st[1][0] not in (first, last):
                    by_frame[g + 1].append((st[1][0], None))
            if last is not None and last != first:
                by_frame[hi + 1].append((last, rid))  # the track carrying r at the end goes on as r's (a link)
                if first is not None:
                    by_frame[hi + 1].append((first, None))  # and the first track, if it goes on elsewhere, gets a new id
        a, b = trk[f], ref[f]
        st, t_of, orf, ot = S[f]
        lab = np.zeros(a.shape, np.int64)
        painted = np.zeros(a.shape, bool)
        used = set()
        for r, rid in paint_at.get(f, []):
            kind, ts = st[r]
            if kind == "miss":
                m = ((yy - orf[r][0]) ** 2 + (xx - orf[r][1]) ** 2 <= disk_r ** 2) & (a == 0) & ~painted
            elif kind == "merge":
                t = ts[0]
                owners = t_of[t]
                ys, xs = np.nonzero(a == t)
                d = np.stack([(ys - orf[o][0]) ** 2 + (xs - orf[o][1]) ** 2 for o in owners])
                win = d.argmin(0) == owners.index(r)
                m = np.zeros(a.shape, bool); m[ys[win], xs[win]] = True
                m &= ~painted
            else:
                m = np.isin(a, ts) & ~painted
                used |= set(ts)
            lab[m] = rid; painted |= m
        ids_painted = {rid for _, rid in paint_at.get(f, [])}
        for t in ot:
            if t in used or t in removed[f]:
                continue
            m = (a == t) & ~painted
            if not m.any():
                continue
            v = rmap.get(t, t)
            if v in ids_painted:                       # the id now belongs to a painted cell in this frame
                v = rmap.setdefault(("dup", t, v), fresh())
            lab[m] = v
        out.append(lab)
    return out


def alarmed_tracks(alarms):
    out = set()
    for a in alarms:
        out.add(int(a["id"]))
        ev = a.get("evidence", {})
        if "likely the same cell as track" in ev:
            out.add(int(ev["likely the same cell as track"]))
    return out


def coverage(trk, ref, S, tracks):
    """Tracker error events (by kind) that involve a flagged track: the track's own mask or link, or a mask on the
    event's reference cell(s) within 2 frames of it. What a strictly track-level job could reach at all."""
    res = tx.classify(((f, a, b) for f, (a, b) in enumerate(zip(trk, ref))))
    n = len(trk)
    hit, tot = defaultdict(int), defaultdict(int)
    for kind, key, f0, f1 in res["seg"]:
        if kind == "artifact":
            ids = {key}
        else:
            cells = key if isinstance(key, tuple) else (key,)
            ids = {u for f in range(max(f0 - 2, 0), min(f1 + 3, n)) for r in cells if r in S[f][0] for u in S[f][0][r][1]}
        tot[kind] += 1; hit[kind] += bool(ids & tracks)
    for kind, r, f1, f2, t1, t2, gap in res["link"]:
        tot[kind] += 1; hit[kind] += bool({t1, t2} & tracks)
    return {k: [hit[k], tot[k]] for k in tot}


def score(labs, ref):
    res = tx.classify(((f, a, b) for f, (a, b) in enumerate(zip(labs, ref))))
    s = tx.summary(res)
    seg = sum(s[k]["events"] for k in tx.SEG_KINDS)
    link = sum(s[k]["events"] for k in ("break", "wrong link"))
    return {"total": seg + link, "seg": seg, "link": link, **{k: s[k]["events"] for k in tx.SEG_KINDS + ("break", "wrong link")}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--card", type=Path, required=True)
    p.add_argument("--policy", type=Path, default=ROOT / "policies/qwen38_sft.yaml")
    p.add_argument("--alarms", type=Path, required=True)
    p.add_argument("--events", type=Path, help="sample.json: keep only the alarms inside these events (as the token oracle)")
    p.add_argument("--modes", nargs="+", default=["local", "whole", "all"])
    p.add_argument("--out", type=Path)
    p.add_argument("--near", action="store_true", help="jobs also fix reference cells near the alarm (not track-level)")
    p.add_argument("--save", type=Path, help="write each mode's labels as <save>_<mode>/SEG/man_seg###.tif")
    a = p.parse_args()
    cfg.use(a.card, a.policy)
    card, pol = cfg.card(), cfg.policy()
    alarms = json.loads(a.alarms.read_text())
    if a.events:
        evs = json.loads(a.events.read_text())
        alarms = [x for x in alarms if any(int(x["id"]) in e["focus"] and e["frames"][0] <= x["t"] <= e["frames"][1] for e in evs)]
    trk, ref = load(card)
    S = states(trk, ref)
    disk_r, near_px = pol.px("apply.missed_disk_radius"), pol.px("events.track.touch") if a.near else 0
    res = {"sequence": card.sequence, "alarms": len(alarms), "near": a.near, "tracker": score(trk, ref),
           "coverage": coverage(trk, ref, S, alarmed_tracks(alarms))}
    print(json.dumps({k: res[k] for k in ("tracker", "alarms", "coverage")}), flush=True)
    for mode in a.modes:
        paint, remove = jobs(alarms, S, len(trk), mode, near_px)
        labs = compose(trk, ref, S, paint, remove, disk_r)
        res[mode] = {**score(labs, ref), "cells": len(paint), "cell_frames": sum(map(len, paint.values())), "removed": len(remove)}
        print(json.dumps({mode: res[mode]}), flush=True)
        if a.save:
            d = Path(f"{a.save}_{mode}") / "SEG"; d.mkdir(parents=True, exist_ok=True)
            for f, l in enumerate(labs):
                tifffile.imwrite(d / f"man_seg{f:03d}.tif", l.astype(np.uint32), compression="zlib")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
