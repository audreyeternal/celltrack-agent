"""Scripted repair episodes for the relabelled merge cases, built from the reference (2026-11-26).

After the relabelling (agentic_cases.py relabel: a merge is also a target of the events on the swallowed cell's track)
a training case can have a merge target no recorded episode repaired. Here the episode is written by rule from the
reference's answer and played through the same loop, tools and scoring as a model's episode (agentic_script.Scripted),
and it is kept only if the scorer calls it clean: finished, every target gone, no new error in the whole field.

The repair, per reference cell of the case's merge and miss targets, over the frames around them in which the cell has
no mask of its own:
  the cell shares a mask with one other cell   split_detection, points on the two cells, each part to the track that
                                               holds that cell just before (else just after) these frames
  the cell has no mask                         run_sam with a point on the cell (other cells within 30 px as negative
                                               points, a box of the cell's size) and add_detection to its track; if
                                               that episode is not clean, a second try prompts the cell where it has
                                               its own mask next to the gap and follows it into the gap
  its track before and after differ            link_tracks; when its track goes on after these frames with the other
                                               cell (the two traded tracks in the shared mask), swap_identities from
                                               the next frame on, then link_tracks for the other cell
The episode: inspect_frames over those frames; then further looks, one a turn and only those the case's edits rest
on (a split: zoom_in on the shared frame without the outlines; traded tracks: inspect_motion of their paths; a link:
inspect_lineage of the track that ends); the run_sam calls (if any); one apply_edit; finish. Which of the looks a
training row keeps is not decided here: agentic_voi.py probes after which turn the student already decides right, and
agentic_curate.py cuts the row there and takes the student's own decision. The text of a turn names the tracks, frames and what the tool results
before it show (sizes and distances are those the tools print); the positions come from the reference.

A case that also has targets of other kinds (a break, a split, a wrong link) is written only with --extend RUN ...: a
stored episode of one of the runs that repaired those targets and left the merge is replayed up to its last edit, the
merge repair is planned on the tracking that leaves and appended (its finish summary after the earlier one's).

Not written (skipped.jsonl says why): a cell in pieces, three cells under one mask, a cell with no track before or
after, more than --max-gap frames without a mask, a track that lies on another cell in the frames to repair. An
episode is not kept either when a run_sam mask it uses is outside the cell size the tool states for that place.

  python scripts/run/agentic_merge_script.py --cases work/agentic/train1/cases_merge_owners.json \\
      --ids ids.json --out work/agentic/train1/scripted_merge_v1
"""
import argparse, json, math, re, shutil, sys
from pathlib import Path
from types import SimpleNamespace as NS
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.agentic.state import State
from scripts.run import agentic_probe as P
from harness.agentic import score as S
from harness.agentic.tools import draws_disk
from scripts.run.agentic_script import Scripted


class Skip(Exception):
    pass


def side(dx, dy):
    """Where (dx, dy) lies, in picture terms (y grows downward)."""
    h = "left" if dx < -3 else "right" if dx > 3 else ""
    v = "upper" if dy < -3 else "lower" if dy > 3 else ""
    return (v + " " + h).strip() or "middle"


def frames_text(fs):
    fs = sorted(fs)
    return f"frame {fs[0]}" if len(fs) == 1 else f"frames {fs[0]}-{fs[-1]}" if fs[-1] - fs[0] == len(fs) - 1 else "frames " + ", ".join(map(str, fs))


def build(case, found, state, max_gap=4, reach=6, more=False, follow=False, obs0=0):
    by_f = {x[0]: x for x in found}
    n = len(found)
    kinds = {t["kind"] for t in case["targets"]}
    if kinds - {"merge", "miss"}:
        raise Skip(f"targets of other kinds: {sorted(kinds - {'merge', 'miss'})}")
    r_of = lambda f, r: by_f[f][5].get(r, [])
    t_of = lambda f, t: by_f[f][4].get(t, [])
    here = lambda f, r: r in by_f[f][3]

    def clean(f, r):
        if not (0 <= f < n) or not here(f, r):
            return None
        ts = r_of(f, r)
        return ts[0] if len(ts) == 1 and t_of(f, ts[0]) == [r] else None

    cells = {}                                   # reference cell -> the frames the targets name it in
    for t in case["targets"]:
        for r in (t["key"] if t["kind"] == "merge" else [t["key"]]):
            cells.setdefault(r, set()).update(range(t["first"], t["last"] + 1))
    runs = {}                                    # (cell, first frame) -> (first, last, track before, track after)
    for r, fs in cells.items():
        bad = [f for f in range(max(0, min(fs) - reach), min(n - 1, max(fs) + reach) + 1) if here(f, r) and clean(f, r) is None]
        segs = []
        for f in bad:
            if segs and f == segs[-1][-1] + 1:
                segs[-1].append(f)
            else:
                segs.append([f])
        for seg in segs:
            if not set(seg) & fs:
                continue                         # a stretch the targets do not name
            lo, hi = seg[0], seg[-1]
            tb, ta = clean(lo - 1, r), clean(hi + 1, r)
            if (lo - 1 >= 0 and here(lo - 1, r) and tb is None) or (hi + 1 < n and here(hi + 1, r) and ta is None):
                raise Skip(f"cell {r}: no clean mask within {reach} frames of the target")
            runs[(r, lo)] = (lo, hi, tb, ta)

    def own_track(r, f):
        """The track of cell r around frame f: its clean track just before the frames it has no own mask in, else after."""
        for (q, _), (lo, hi, tb, ta) in runs.items():
            if q == r and lo <= f <= hi:
                if tb is None and ta is None:
                    raise Skip(f"cell {r} has no track before or after")
                return tb if tb is not None else ta
        t = clean(f, r)
        if t is not None:
            return t
        for d in range(1, reach + 1):
            for g in (f - d, f + d):
                t = clean(g, r)
                if t is not None:
                    return t
        raise Skip(f"cell {r} has no clean mask near frame {f}")

    splits, adds, links, swaps, seen, joins = [], [], [], [], set(), []
    for (r, _), (lo, hi, tb, ta) in sorted(runs.items()):
        none = []
        for f in range(lo, hi + 1):
            if not here(f, r):
                raise Skip(f"cell {r} is not in the reference in frame {f}")
            ts = r_of(f, r)
            if not ts:
                none.append(f)
            elif len(ts) > 1:
                raise Skip(f"cell {r} is in pieces in frame {f}")
            else:
                t, rs = ts[0], t_of(f, ts[0])
                if len(rs) == 1:
                    raise Skip(f"cell {r} frame {f}: unexpected clean mask inside the run")
                if len(rs) != 2:
                    raise Skip(f"{len(rs)} cells under one mask in frame {f}")
                if (f, t) in seen:
                    continue
                seen.add((f, t))
                a, b = rs
                ia, ib = own_track(a, f), own_track(b, f)
                if ia == ib:
                    raise Skip(f"both cells of the merge in frame {f} have track {ia}")
                for i in (ia, ib):
                    if i != t and f in state.frames_of(i):
                        raise Skip(f"track {i} already has a mask in frame {f}")
                pa, pb = by_f[f][3][a], by_f[f][3][b]
                splits.append({"frame": f, "track": t, "cells": (a, b), "ids": (ia, ib),
                               "points": [[round(pa[1]), round(pa[0])], [round(pb[1]), round(pb[0])]]})
        if len(none) > max_gap:
            raise Skip(f"cell {r} has no mask in {len(none)} frames")
        i = own_track(r, lo)
        for f in none:
            y, x, area = by_f[f][3][r][:3]
            rho = math.sqrt(area / math.pi) + 3
            neg = [[round(o[1]), round(o[0])] for q, o in by_f[f][3].items() if q != r and math.hypot(o[0] - y, o[1] - x) < 30]
            adds.append({"frame": f, "cell": r, "track": i, "point": [round(x), round(y)], "neg": neg,
                         "box": [round(x - rho), round(y - rho), round(x + rho), round(y + rho)]})
        if follow and none:                      # one prompt on the cell where it has its own mask, followed into the gap
            g = lo - 1 if tb is not None else hi + 1
            reach_f = (none[-1] - g) if g < lo else (g - none[0])
            if reach_f > 8:
                raise Skip(f"cell {r}: the gap is {reach_f} frames from its nearest own mask")
            y, x, area = by_f[g][3][r][:3]
            rho = math.sqrt(area / math.pi) + 3
            for a_ in adds[-len(none):]:
                a_["from"] = {"frame": g, "point": [round(x), round(y)], "box": [round(x - rho), round(y - rho), round(x + rho), round(y + rho)],
                              "propagate_forward" if g < lo else "propagate_backward": reach_f}
        for f in range(lo, hi + 1):              # the cell's track must be free in these frames, the shared mask apart
            if f in state.frames_of(i) and not any(s["frame"] == f and s["track"] == i for s in splits):
                raise Skip(f"track {i} of cell {r} lies on another cell in frame {f}")
        if tb is not None and ta is not None and tb != ta:
            joins.append((hi, tb, ta))
    # a cell whose track goes on after these frames, on the other cell: the tracker let the two trade tracks in the
    # shared mask. Exchange the two numbers from the next frame on, then join what is left.
    now = {}                                     # a track's number after the exchanges, for the frames after the merge
    for hi, tb, ta in joins:
        if state.frames_of(tb)[-1] > hi:
            swaps.append((tb, ta, hi + 1))
            now[tb] = ta
    alias = {}                                   # a track linked into another goes by that one's number afterwards
    name = lambda t: name(alias[t]) if t in alias else t
    for hi, tb, ta in sorted(joins):
        if state.frames_of(tb)[-1] > hi:
            continue
        ta = now.get(ta, ta)
        if state.frames_of(ta)[0] <= hi and ta not in now.values():
            raise Skip(f"track {ta} starts before frame {hi + 1}, on another cell")
        tb, ta = name(tb), name(ta)
        if tb == ta:
            continue
        links.append((tb, ta))
        alias[ta] = tb
    if not splits and not adds and not links and not swaps:
        raise Skip("nothing to repair by this rule")

    # the episode
    fs = sorted({s["frame"] for s in splits} | {a["frame"] for a in adds})
    pts = [p for s in splits for p in s["points"]] + [a["point"] for a in adds]
    cx, cy = round(sum(p[0] for p in pts) / len(pts)), round(sum(p[1] for p in pts) / len(pts))
    f0, f1 = max(0, fs[0] - 3), min(n - 1, fs[-1] + 3)
    if f1 - f0 > 15:
        raise Skip(f"the repair spans frames {fs[0]}-{fs[-1]}")
    foc = case["focus"][0]
    ev = (case.get("alarms") or [{}])[0].get("evidence") or {}
    what = (f"starts at frame {ev['start']}" if "start" in ev else f"ends at frame {ev['end']}" if "end" in ev
            else f"is flagged around frame {case['t']}")
    first = (f"The frames around frame {fs[0]} are not settled yet. I'll look at frames {f0}-{f1} there." if more else
             f"Track {ev.get('track', foc)} {what}. I'll look at frames {f0}-{f1} around that spot to see where its cell "
             f"is in the frames next to it.")
    plan = [{"say": first,
             "calls": [{"name": "inspect_frames", "args": {"start_frame": f0, "end_frame": f1, "center": [cx, cy], "roi_size": 96}}]}]
    seen_txt, groups = [], {}
    for s in splits:
        (ia, ib), (pa, pb) = s["ids"], s["points"]
        other, po, pk = (ib, pb, pa) if ia == s["track"] else (ia, pa, pb)
        groups.setdefault((s["track"], ia, ib), []).append((s["frame"], side(po[0] - pk[0], po[1] - pk[1]), other))
    for (t, ia, ib), g in groups.items():
        where = frames_text([f for f, _, _ in g])
        if t in (ia, ib):
            sides = list(dict.fromkeys(sd for _, sd, _ in g))
            seen_txt.append(f"in {where} track {t}'s mask seems to cover two cells, its own and, on its {' to '.join(sides[:2])} side, "
                            f"the cell of track {g[0][2]}")
        else:
            seen_txt.append(f"in {where} the mask of track {t} seems to cover two cells, those of tracks {ia} and {ib}")
    for i in sorted({a["track"] for a in adds}):
        gs = [a["frame"] for a in adds if a["track"] == i]
        seen_txt.append(f"the cell of track {i} is visible without a mask in {frames_text(gs)}")
    seen_txt = "; ".join(seen_txt)
    seen_txt = seen_txt[0].upper() + seen_txt[1:]
    # further looks before the edit, one a turn and only those this case's edits rest on: a split, the shared frame
    # without the outlines; traded tracks, their paths; a link, what ends and starts around the track that ends.
    # agentic_voi.py then finds, per case, after which of these turns the student already decides right, and
    # agentic_curate.py keeps the turns up to there, so a row has no look the student does not need.
    looks, obs = [], obs0 + 1                    # (call, what it is for, what it shows)
    ob = lambda k: f"obs_{k:02d}"
    o_frames = o_zoom = ob(obs)
    if splits:
        s0 = splits[0]
        f, t = s0["frame"], s0["track"]
        xs, ys = [q[0] for q in s0["points"]], [q[1] for q in s0["points"]]
        obs += 1
        o_zoom = ob(obs)
        looks.append(({"name": "zoom_in", "args": {"frame": f, "bbox": [min(xs) - 22, min(ys) - 22, max(xs) + 22, max(ys) + 22], "show_masks": False}},
                      f"look at frame {f} without the outlines", f"without the outline, frame {f} shows two cells under that mask ({o_zoom})"))
    if swaps:
        ids = list(dict.fromkeys([i for sw in swaps for i in sw[:2]] + [i for s in splits for i in s["ids"]] + [i for l in links for i in l]))[:4]
        obs += 1
        looks.append(({"name": "inspect_motion", "args": {"track_ids": ids, "start_frame": f0, "end_frame": f1}},
                      f"compare the paths of tracks {', '.join(map(str, ids))} through these frames",
                      "; ".join(f"from frame {fr} on track {tb} runs on along the other cell's path and track {ta} along the one track {tb} had before" for tb, ta, fr in swaps)
                      + f" ({ob(obs)})"))
    if links:
        tb, ta = links[0]
        obs += 1
        e, b = state.frames_of(tb)[-1], state.frames_of(ta)[0]
        fact = f"track {tb} ends and track {ta} takes its cell up ({ob(obs)})"
        if e < b and not swaps:
            pe, pb = state.pos(tb, e), state.pos(ta, b)
            fact = (f"track {ta} starts in frame {b}, {math.hypot(pe[0] - pb[0], pe[1] - pb[1]):.0f} px from where track {tb} ends in "
                    f"frame {e} ({ob(obs)})")
        looks.append(({"name": "inspect_lineage", "args": {"track_id": tb}}, f"check what ends and starts around track {tb}", fact))
    cap = lambda x: x[0].upper() + x[1:]
    for call, what_for, shows in looks:
        plan.append({"say": f"{seen_txt}. I'll {what_for}.", "calls": [call]})
        seen_txt = cap(shows)
    edits = [{"operation": "split_detection", "frame": s["frame"], "track_id": s["track"], "points": s["points"], "assign": list(s["ids"])}
             for s in splits]
    todo = []
    if splits:
        todo.append("split the shared mask" + ("s" if len(splits) > 1 else "") + " between the two cells")
    if adds:
        calls, prompts = [], {}
        for a in adds:
            if "from" in a:                      # the adds of one gap share one prompt
                key = json.dumps(a["from"], sort_keys=True)
                if key not in prompts:
                    src = dict(a["from"])
                    calls.append({"name": "run_sam", "args": {"frame": src.pop("frame"), "points": [src.pop("point")], "box": src.pop("box"), **src}})
                    prompts[key] = len(calls)
                k = prompts[key]
            else:
                args = {"frame": a["frame"], "points": [a["point"]] + a["neg"], "box": a["box"]}
                if a["neg"]:
                    args["point_labels"] = [1] + [0] * len(a["neg"])
                calls.append({"name": "run_sam", "args": args})
                k = len(calls)
            edits.append({"operation": "add_detection", "frame": a["frame"], "mask_id": f"m{k}", "track_id": a["track"]})
        how = (f"I'll outline that cell where it has its own mask and follow it into {frames_text([a['frame'] for a in adds])}."
               if follow else f"I'll outline that cell in {frames_text([a['frame'] for a in adds])}.")
        plan.append({"say": f"{seen_txt}. {how}", "calls": calls})
        todo.append(f"add the new mask{'s' if len(adds) > 1 else ''} to track {', '.join(str(i) for i in sorted({a['track'] for a in adds}))}")
        lead = f"The mask{'s lie' if len(adds) > 1 else ' lies'} on the cell. "
    else:
        lead = seen_txt + ". "
    for tb, ta, f in swaps:
        edits.append({"operation": "swap_identities", "track_a": tb, "track_b": ta, "frame": f})
        todo.append(f"exchange tracks {tb} and {ta} from frame {f} on, where track {tb} goes on with the other cell")
    for tb, ta in links:
        edits.append({"operation": "link_tracks", "source_track": tb, "target_track": ta})
        todo.append(f"link track {tb} to track {ta}, the same cell")
    plan.append({"say": lead + "I'll " + (", ".join(todo[:-1]) + " and " + todo[-1] if len(todo) > 1 else todo[0]) + ".",
                 "calls": [{"name": "apply_edit", "args": {"edits": edits}}]})
    done = []
    if splits:
        done.append(f"track {', '.join(str(t) for t in sorted({s['track'] for s in splits}))}'s mask in "
                    f"{frames_text([s['frame'] for s in splits])} covered two cells and is split ({o_frames}, {o_zoom})")
    if adds:
        done.append(f"the cell of track {', '.join(str(i) for i in sorted({a['track'] for a in adds}))} got its missing mask"
                    f"{'s' if len(adds) > 1 else ''} in {frames_text([a['frame'] for a in adds])}")
    if swaps:
        done.append("; ".join(f"after it track {tb} went on with the other cell, so tracks {tb} and {ta} exchange numbers from frame {f} on"
                              for tb, ta, f in swaps))
    if links:
        done.append("; ".join(f"tracks {tb} and {ta} are one cell and are joined" for tb, ta in links))
    plan.append({"say": "", "calls": [{"name": "finish", "args": {"decision": "corrected", "confidence": 0.9,
                                                                  "summary": (". ".join(d[0].upper() + d[1:] for d in done)) + "."}}]})
    return plan


def play(case, plan, out, capture=None):
    """Run a plan as an episode in out/<case id>/ (agentic_script.play's way); capture: a dict that gets the State."""
    args = NS(out=out, mode="agent", max_calls=24, harness=2, inline=False, no_prefetch=False, seed=None, model="scripted",
              max_tokens=0, temperature=None, max_turns=60, max_cost=0)
    tj = out / case["id"] / "trajectory.json"
    if tj.exists():
        tj.unlink()
    orig = P.State
    if capture is not None:
        P.State = lambda card: capture.setdefault("s", orig(card))
    try:
        return P.episode(case, args, Scripted(plan), None, [0.0])
    finally:
        P.State = orig


def earlier(case, runs):
    """A stored episode that repaired the case's other targets and only left the merge the relabelling added: its turns
    up to the last edit as a plan, and its finish summary. None if there is none."""
    key = lambda tg: json.dumps(tg.get("key", tg.get("ref"))) + str(tg["first"])
    new = {key(tg) for tg in case["targets"]}
    for run in runs:
        p = run / case["id"] / "trajectory.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text())
        sc = t.get("score") or {}
        if t["status"] != "finished" or not sc or sc["introduced"] or draws_disk(t["turns"]):
            continue
        old = {key(tg): x["left"] for tg, x in zip(t["case"]["targets"], sc["targets"])}
        if not old or any(old.values()) or set(old) - new:
            continue
        if any("| error]" in c["result"].split("\n")[0] for tr in t["turns"] for c in tr["calls"]) or not all(tr["calls"] for tr in t["turns"]):
            continue
        turns = [{"say": tr["content"], "calls": [{"name": c["name"], "args": json.loads(c["arguments"])} for c in tr["calls"] if c["name"] != "finish"]}
                 for tr in t["turns"]]
        turns = [tr for tr in turns if tr["calls"]]
        last = max((j for j, tr in enumerate(turns) if any(c["name"] == "apply_edit" for c in tr["calls"])), default=None)
        if last is None:
            continue
        return turns[:last + 1], (t.get("finish") or {}).get("summary") or "", set(old), run.name
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True, help="a json list of case ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-gap", type=int, default=4)
    ap.add_argument("--dry", action="store_true", help="build the plans only")
    ap.add_argument("--keep", action="store_true", help="leave the cases that already have a clean episode in --out")
    ap.add_argument("--extend", nargs="*", type=Path, default=[], help="runs whose stored episodes may be extended: for a case "
                    "with targets of other kinds, an episode that repaired those and left the merge")
    a = ap.parse_args()
    cases = {c["id"]: c for c in json.loads(a.cases.read_text())}
    (a.out / "plans").mkdir(parents=True, exist_ok=True)
    skipped, n_clean = [], 0
    for cid in json.loads(a.ids.read_text()):
        case = cases[cid]
        tj = a.out / cid / "trajectory.json"
        if tj.exists() and a.keep:
            n_clean += 1
            continue
        found, _ = P.base_of(case["well"])
        src = None
        try:
            if {t["kind"] for t in case["targets"]} - {"merge", "miss"}:
                got = earlier(case, a.extend)
                if got is None:
                    raise Skip(f"targets of other kinds: {sorted({t['kind'] for t in case['targets']} - {'merge', 'miss'})}, "
                               f"and no stored episode that repaired them")
                head, summary, done_keys, src = got
                box = {}
                play(case, head, a.out / "_prefix", box)          # the earlier episode's edits, to plan on what they leave
                key = lambda tg: json.dumps(tg.get("key", tg.get("ref"))) + str(tg["first"])
                rest = dict(case, targets=[t for t in case["targets"] if key(t) not in done_keys])
                n_obs = sum(len(tr["calls"]) for tr in head)
                tail = build(rest, S.after_findings(box["s"], found), box["s"], a.max_gap, more=True, obs0=n_obs)
                k = sum(1 for tr in head for c in tr["calls"] if c["name"] == "run_sam")       # mask numbers go on
                for tr in tail:
                    for c in tr["calls"]:
                        for e in c["args"].get("edits") or []:
                            if e.get("mask_id"):
                                e["mask_id"] = f"m{int(e['mask_id'][1:]) + k}"
                fin = tail[-1]["calls"][0]["args"]
                fin["summary"] = (summary.rstrip() + " " if summary else "") + fin["summary"]
                plan = head + tail
            else:
                plan = build(case, found, State(P.card_of(case["well"])), a.max_gap)
        except Skip as ex:
            skipped.append({"case": cid, "kind": case["kind"], "stage": "plan", "why": str(ex)})
            print(f"{cid} [{case['kind']}] no plan: {ex}", flush=True)
            continue
        (a.out / "plans" / f"{cid}.json").write_text(json.dumps(plan, indent=1))
        if a.dry:
            continue
        for attempt in (0, 1):
            traj = play(case, plan, a.out)
            sc = traj.get("score") or {}
            errs = [c["result"].split("\n")[1][:200] for tr in traj["turns"] for c in tr["calls"] if "| error]" in c["result"].split("\n")[0]]
            px, k, size = {}, 0, []                  # (mask, frame) -> (px, the cell size the tool states there)
            for tr in traj["turns"]:
                for c in tr["calls"]:
                    if c["name"] == "run_sam":
                        k += 1
                        m = re.search(r"A single cell here is about (\d+)-(\d+) px", c["result"])
                        for f, v in re.findall(r"frame (\d+): (\d+) px at", c["result"]):
                            px[(f"m{k}", int(f))] = (int(v), int(m.group(1)), int(m.group(2))) if m else None
                    for e in (json.loads(c["arguments"]).get("edits") or []) if c["name"] == "apply_edit" else []:
                        v = px.get((e.get("mask_id"), e.get("frame")))
                        if v and not v[1] <= v[0] <= v[2]:
                            size.append(f"frame {e['frame']}: mask of {v[0]} px where a cell is {v[1]}-{v[2]} px")
            ok = (traj["status"] == "finished" and sc and not sc["introduced"] and all(x["left"] == 0 for x in sc["targets"])
                  and not errs and not size)
            if ok or attempt or src or not any(c["name"] == "run_sam" for tr in plan for c in tr["calls"]):
                break
            try:                                     # the other way of prompting: follow the cell from its own mask
                plan = build(case, found, State(P.card_of(case["well"])), a.max_gap, follow=True)
                (a.out / "plans" / f"{cid}.json").write_text(json.dumps(plan, indent=1))
            except Skip:
                break
        n_clean += bool(ok)
        if ok and src:
            (a.out / cid / "extends.txt").write_text(src + "\n")
        if not ok:
            skipped.append({"case": cid, "kind": case["kind"], "stage": "play", "status": traj["status"], "tool_errors": errs,
                            "mask_size": size, "targets": sc.get("targets"), "introduced": sc.get("introduced")})
            (a.out / cid / "trajectory.json").rename(a.out / cid / "not_clean.json")
    shutil.rmtree(a.out / "_prefix", ignore_errors=True)
    (a.out / "skipped.jsonl").write_text("".join(json.dumps(s) + "\n" for s in skipped))
    print(f"{n_clean} clean episodes, {len(skipped)} cases without one -> {a.out}")


if __name__ == "__main__":
    main()
