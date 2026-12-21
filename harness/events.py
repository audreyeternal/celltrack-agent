"""Alarms -> events (L0): group alarms into events and give each a frame window and a crop.

Rule "dist": alarms <=T frames and <=R px apart. Rule "track": alarms <=T frames apart that involve a common
track (an alarm involves its own track and every track within TOUCH px of it in frame t or t+1); the window
is then extended to tracks that end just before it or start just after it next to an involved track.
Rule "alarm" (track-level): as "track", but an alarm involves only its own track and the partner track the screen
names ("likely the same cell as track"), not the tracks around it; both are the event's focus (outlined in cyan).
Its windows use the "track" rule's settings unless the policy has events.alarm.
Rule "pair": as "alarm", and an alarmed track end and an alarmed track start close in time and place (events.pair.gap,
events.pair.radius) go into one event even when the screen names no partner, together with the track that took the
ended cell's place while leaving the started cell's (events.pair.jumper): one tracker error that leaves two endpoints and
an identity jump (a swap) is then one window, not two windows answered apart.
"""
import json
import numpy as np, tifffile

from .data import frame_stats, track_ranges
from . import config as cfg



def cluster(alarms, T, R):
    n = len(alarms)
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    t = np.array([a["t"] for a in alarms]); yx = np.array([a["yx"] for a in alarms]); ids = [a["id"] for a in alarms]
    for i in range(n):
        near = np.nonzero((np.abs(t - t[i]) <= T) & (np.arange(n) > i))[0]
        for j in near:
            if ids[i] == ids[j] or np.hypot(*(yx[i] - yx[j])) <= R:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def window(alarms, idx, shape, n_frames):
    """Frames before..after the alarms, crop = their bounding box + margin, at least min_side wide."""
    pol = cfg.policy()
    PAD_BEFORE, PAD_AFTER = pol.frames("events.window.before"), pol.frames("events.window.after")
    MARGIN, MIN_SIDE = pol.px("events.window.margin"), pol.px("events.window.min_side")
    t = [alarms[i]["t"] for i in idx]; yx = np.array([alarms[i]["yx"] for i in idx])
    f0, f1 = max(0, min(t) - PAD_BEFORE), min(n_frames - 1, max(t) + PAD_AFTER)
    y0, x0 = yx.min(0) - MARGIN; y1, x1 = yx.max(0) + MARGIN
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    hy, hx = max(y1 - y0, MIN_SIDE) / 2, max(x1 - x0, MIN_SIDE) / 2
    return f0, f1, max(0, cy - hy), max(0, cx - hx), min(shape[0], cy + hy), min(shape[1], cx + hx)


def involved(alarms, fs):
    """Per alarm: its own track and every track within TOUCH px of it in frame t or t+1 (the cells it touches)."""
    TOUCH = cfg.policy().px("events.track.touch")
    inv = []
    for x in alarms:
        s = {int(x["id"])}
        for f in (x["t"], x["t"] + 1):
            for i, (y, xx, a) in fs.get(f, {}).items():
                if np.hypot(y - x["yx"][0], xx - x["yx"][1]) <= TOUCH:
                    s.add(i)
        inv.append(s)
    return inv


def partners(alarms):
    """Per alarm: its own track and the partner track the screen names, nothing around them (rule "alarm")."""
    out = []
    for x in alarms:
        s = {int(x["id"])}
        p = (x.get("evidence") or {}).get("likely the same cell as track")
        if p is not None:
            s.add(int(p))
        out.append(s)
    return out


def paired(alarms, inv, fs):
    """Rule "pair": join an alarmed end (track a, last frame te, at yx_a) and an alarmed start (track b, first frame ts,
    at yx_b) when 1 <= ts - te <= gap and |yx_a - yx_b| <= radius; a third track present in te and ts that sits
    within jumper of yx_b in te and of yx_a in ts (it left b's place and took a's) joins them."""
    pol = cfg.policy()
    GAP, R, J = pol.frames("events.pair.gap"), pol.px("events.pair.radius"), pol.px("events.pair.jumper")
    inv = [set(s) for s in inv]
    side = ["end" if "end" in (x.get("evidence") or {}) else "start" for x in alarms]
    ends = [i for i, s in enumerate(side) if s == "end"]
    starts = [j for j, s in enumerate(side) if s == "start"]
    n_pair = n_jump = 0
    for i in ends:
        a, te, ya = int(alarms[i]["id"]), alarms[i]["t"], np.array(alarms[i]["yx"])
        for j in starts:
            b, ts, yb = int(alarms[j]["id"]), alarms[j]["t"], np.array(alarms[j]["yx"])
            if a == b or not 1 <= ts - te <= GAP or np.hypot(*(ya - yb)) > R:
                continue
            both = {a, b}
            for k, (y, x, _) in fs.get(ts, {}).items():
                if k in both or k not in fs.get(te, {}):
                    continue
                y0, x0, _ = fs[te][k]
                if np.hypot(y - ya[0], x - ya[1]) <= J and np.hypot(y0 - yb[0], x0 - yb[1]) <= J:
                    both.add(k); n_jump += 1
            inv[i] |= both; inv[j] |= both; n_pair += 1
    print(f"pair rule: {n_pair} end-start pairs joined, {n_jump} jumping tracks added")
    return inv


def _key(rule, k):
    """events.<rule>.<k>; rules "alarm" and "pair" fall back to the "track" settings."""
    pol = cfg.policy()
    if rule in ("alarm", "pair") and pol.get(f"events.alarm.{k}", None) is None:
        rule = "track"
    return f"events.{rule}.{k}"


def cluster_tracks(alarms, inv, T):
    n = len(alarms)
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    t = np.array([a["t"] for a in alarms])
    for i in range(n):
        for j in np.nonzero((np.abs(t - t[i]) <= T) & (np.arange(n) > i))[0]:
            if inv[i] & inv[j]:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def split_wide(al, g, inv, T, shape, n_frames, ranges, rule):
    """A group too large to be asked as the model was trained, cut in two at the median of its alarms along the wider
    axis, each half regrouped by cluster_tracks (it may fall apart into groups of its own) and cut again until each
    fits. Too large: a crop wider than events.window.max_side, or a window (max_len frames) holding more involved
    tracks than events.window.max_focus. Both limits are the largest the training events had (work/allsets_v1, 2026-11-20:
    crops at most 15.1 d, at most 41 focus tracks); where cells are dense, groups chain from track to track until one
    spans the whole frame (NE023: one event held 63% of the alarms, 88 d wide, thousands of focus tracks, too large to
    be asked at all). A track whose alarms fall on both sides of a cut is the focus of an event on each side; the
    composition decides between them. Without max_side or max_focus in the policy nothing is cut by it."""
    pol = cfg.policy()
    MAX = pol.px("events.window.max_side") if pol.get("events.window.max_side", None) is not None else None
    MAXF = pol.get("events.window.max_focus", None)
    if MAX is None and MAXF is None:
        return [g]
    LIM = max_len(rule)
    def focus_per_window(h):
        be = np.array([ranges[k] for k in set().union(*(inv[i] for i in h)) if k in ranges]).reshape(-1, 2)
        t = [al[i]["t"] for i in h]
        return max(int(((be[:, 0] <= s + LIM - 1) & (be[:, 1] >= s)).sum()) for s in range(max(0, min(t) - LIM), max(t) + 1))
    out, todo = [], [g]
    while todo:
        h = todo.pop()
        w = window(al, h, shape, n_frames)
        wide = MAX is not None and max(w[4] - w[2], w[5] - w[3]) > MAX
        if len(h) < 2 or not (wide or (MAXF is not None and focus_per_window(h) > MAXF)):
            out.append(h)
            continue
        yx = np.array([al[i]["yx"] for i in h], float)
        ax = int(np.ptp(yx[:, 1]) > np.ptp(yx[:, 0]))
        order = np.argsort(yx[:, ax], kind="stable")
        halves = [[h[k] for k in order[:len(h) // 2]], [h[k] for k in order[len(h) // 2:]]]
        for half in halves:
            for c in cluster_tracks([al[i] for i in half], [inv[i] for i in half], T):
                todo.append([half[k] for k in c])
    return out


def max_len(rule):
    """Events longer than this many frames are not sampled."""
    return cfg.policy().frames(_key(rule, "max_len"))


def planned(ts, f0, f1, rule):
    """Windows for an event too long to ask at once (alarms at frames ts, window f0..f1 longer than max_len): the
    first from f0, each next one beginning with the last chain.overlap frames of the one before, which it is shown
    corrected and leaves as they are (harness.chain.planned), every window max_len frames at most and as few windows
    as that allows. Among the cuts that keep the windows that few, a window ends where its alarms lose least: an alarm
    in the last events.window.after frames of a window has fewer frames after it than a window of its own would give
    it, and each such missing frame counts; of equal cuts the latest. Every window but the first holds an alarm of its
    own beyond the overlap."""
    pol = cfg.policy()
    LIM, OVER = max_len(rule), pol.frames("chain.overlap")
    BEFORE, AFTER = pol.frames("events.window.before"), pol.frames("events.window.after")
    out, s = [], f0
    while f1 - s + 1 > LIM:
        n = -(-(f1 - s + 1 - OVER) // (LIM - OVER))                       # windows still needed, this one included
        lo = max(s + BEFORE + AFTER, f1 - (n - 1) * (LIM - OVER))         # a later window cannot make up for a cut before lo
        hi = max(lo, min(s + LIM - 1, max(ts) - 1))
        lost = lambda c: sum(AFTER - (c - t) for t in ts if c - AFTER < t <= c)
        c = min(range(hi, lo - 1, -1), key=lost)
        out.append([s, c])
        s = c - (OVER - 1)
    return out + [[s, f1]]


def alarms():
    """The well's alarm queue (policy alarms.queue, written by scripts/screen/endpoint_detector.py anchors)."""
    return json.loads((cfg.card().workspace / cfg.policy().get("alarms.queue")).read_text())


def crop_of(w, shape):
    f0, f1, y0, x0, y1, x1 = w
    side = int(min(max(y1 - y0, x1 - x0), *shape))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    y0 = int(np.clip(cy - side / 2, 0, shape[0] - side)); x0 = int(np.clip(cx - side / 2, 0, shape[1] - side))
    return [y0, x0, y0 + side, x0 + side]


def close_window(w, inv, fs, ranges, n_frames, rule="track"):
    """Extend a window so a track that ends just before it (or starts just after it) next to an involved
    track is seen while it still exists: a cell that vanished into a neighbour's mask, or reappears.
    The extension never makes an event too long to be asked (max_len): where it would, the window as the alarms gave
    it takes the tracks nearest first, each only if the limit leaves room to reach its end (or start), and a window
    that is already too long is left as the alarms gave it."""
    pol = cfg.policy()
    TOUCH, CLOSE, PAD = pol.px(_key(rule, "touch")), pol.frames(_key(rule, "close")), pol.frames(_key(rule, "close_pad"))
    LIM = max_len(rule)
    a0, a1 = f0, f1 = w[0], w[1]
    def near(k, f):
        if k not in fs.get(f, {}):
            return False
        y, x, _ = fs[f][k]
        return any(j != k and j in fs[f] and np.hypot(fs[f][j][0] - y, fs[f][j][1] - x) <= TOUCH for j in inv)
    for k, (b, e) in ranges.items():
        if f0 - CLOSE <= e < f0 and near(k, e):
            f0 = min(f0, max(0, e - PAD))
        if f1 < b <= f1 + CLOSE and near(k, b):
            f1 = max(f1, min(n_frames - 1, b + PAD))
    if f1 - f0 + 1 > LIM:
        f0, f1, cands = a0, a1, []
        for k, (b, e) in ranges.items():
            if a0 - CLOSE <= e < a0 and near(k, e):
                cands.append((a0 - e, 0, e, max(0, e - PAD)))
            if a1 < b <= a1 + CLOSE and near(k, b):
                cands.append((b - a1, 1, b, min(n_frames - 1, b + PAD)))
        for _, after, reach, full in sorted(cands):
            room = LIM - (f1 - f0 + 1)
            if after and f1 < reach <= f1 + room:
                f1 = min(max(f1, full), f1 + room)
            elif not after and f0 - room <= reach < f0:
                f0 = max(min(f0, full), f0 - room)
    return (f0, f1) + tuple(w[2:])


def make_events(rule):
    card, pol = cfg.card(), cfg.policy()
    al = alarms()
    n_frames = len(list(card.images_dir.glob("t*.tif")))
    shape = tifffile.imread(card.gt() / "SEG" / "man_seg000.tif").shape
    if rule in ("track", "alarm", "pair"):
        fs = frame_stats(card.data_dir, card.sequence, n_frames, card.workspace / "frame_stats_cache.json")
        inv = involved(al, fs) if rule == "track" else partners(al)
        if rule == "pair":
            inv = paired(al, inv, fs)
        T = pol.frames(_key(rule, "t_gap"))
        groups, ranges = cluster_tracks(al, inv, T), track_ranges()
        n0 = len(groups)
        groups = [s for g in groups for s in split_wide(al, g, inv, T, shape, n_frames, ranges, rule)]
        if len(groups) != n0:
            print(f"large groups cut: {n0} groups -> {len(groups)} (events.window.max_side, max_focus)")
    else:
        groups = cluster(al, pol.frames("events.dist.t_gap"), pol.px("events.dist.radius"))
    events, seen = [], set()
    for g in groups:
        w = window(al, g, shape, n_frames)
        ev = {"t": min(al[i]["t"] for i in g), "focus": sorted({int(al[i]["id"]) for i in g}),
              "reasons": sorted({r for i in g for r in al[i]["reasons"]})}
        if rule in ("track", "alarm", "pair"):
            ev["involved"] = sorted(set().union(*(inv[i] for i in g)))
            if rule in ("alarm", "pair"):
                ev["focus"] = ev["involved"]
            w = close_window(w, ev["involved"], fs, ranges, n_frames, rule)
        ev.update(frames=[int(w[0]), int(w[1])], crop=crop_of(w, shape))
        if rule in ("track", "alarm", "pair") and w[1] - w[0] + 1 > max_len(rule) and pol.get("chain.overlap", None):
            plan = planned(sorted(al[i]["t"] for i in g), int(w[0]), int(w[1]), rule)   # asked one window after another
            ev.update(frames=plan[0], plan=plan[1:])
        ev["id"] = f"ev_t{ev['t']:03d}_{ev['focus'][0]}"
        k = 1
        while ev["id"] in seen:   # halves of a cut group can share their first frame and first focus track
            ev["id"] = f"ev_t{ev['t']:03d}_{ev['focus'][0]}_c{k}"; k += 1
        seen.add(ev["id"])
        events.append(ev)
    return events
