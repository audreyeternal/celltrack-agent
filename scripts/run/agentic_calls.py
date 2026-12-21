"""Which tool calls of an agentic episode were of use (2026-11-25). Every evidence call of a trajectory gets labels:

  failed       the call returned an error
  repeat       the same information was already in the context: a picture of a frame and region already shown at
               no less than half the magnification with the same overlay (so a closer look counts), a text call or a run_sam prompt with the same arguments, the
               life of a flagged track that the first message already gave (harness v2)
  overzoom     zoom_in beyond 8x (cells are 12-16 px: interpolation only)
  on_target    the call shows the case's target error: a picture of a frame of the error (+-1) with its place in view,
               or text that names a track of the error (its lineage, its motion, a candidate list that lists it)
  outside      the call shows something the event window does not hold (other frames, or a track's life)
  after_edit   made after the episode's last edit; `changed` when another edit followed it
  cited        the final summary cites the observation

A call is `informative` when it did not fail, is no repeat, is not overzoomed and is on target. These are labels from
what the call showed, not proof that it changed the decision; agentic_voi.py measures that.

  python scripts/run/agentic_calls.py --runs work/agentic/probe1/carbon_agent work/agentic/probe1/qwen_agent ...
"""
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EV = ("zoom_in", "inspect_frames", "inspect_motion", "inspect_lineage", "find_candidates", "run_sam")
PICT = ("zoom_in", "inspect_frames", "run_sam")
RX_FRAME = re.compile(r"frame (\d+): region x (\d+)-(\d+), y (\d+)-(\d+)")
RX_ZOOM = re.compile(r"Frame (\d+), region x (\d+)-(\d+), y (\d+)-(\d+) at ([\d.]+) display")
RX_SAMF = re.compile(r"frame (\d+): (\d+) px at \((\d+),(\d+)\)")
RX_TRACK = re.compile(r"track (\d+)")


def views(l):
    """[(frame, x0, y0, x1, y1, scale, masks)] of a picture call."""
    a = l["args"] if isinstance(l["args"], dict) else {}
    out = []
    if l["name"] == "zoom_in":
        for f, x0, x1, y0, y1, s in RX_ZOOM.findall(l["text"]):
            out.append((int(f), int(x0), int(y0), int(x1), int(y1), float(s), a.get("show_masks", True)))
    elif l["name"] == "inspect_frames":
        side = max(48.0, min(640.0, float(a.get("roi_size") or 160)))
        for f, x0, x1, y0, y1 in RX_FRAME.findall(l["text"]):
            out.append((int(f), int(x0), int(y0), int(x1), int(y1), 512 / side, a.get("show_masks", True)))
    elif l["name"] == "run_sam":
        for f, _, x, y in RX_SAMF.findall(l["text"]):
            x, y = int(x), int(y)
            out.append((int(f), x - 60, y - 60, x + 60, y + 60, 3.0, True))
    return out


def targets_of(case):
    """[(first, last, x, y, ids)] of the case's target errors."""
    return [(t["first"], t["last"], t["x"], t["y"], set(t["ids"])) for t in case["targets"]]


def label(traj):
    case = traj["case"]
    tg = targets_of(case)
    tids = set().union(*[t[4] for t in tg]) if tg else set()
    f0, f1 = case["frames"]
    y0, x0, y1, x1 = case["crop"]
    summ = (traj.get("finish") or {}).get("summary") or ""
    cited = set(int(x) for x in re.findall(r"obs_(\d+)", summ))
    for a, b in re.findall(r"obs_(\d+)\s*[-–]\s*(?:obs_)?(\d+)", summ):
        cited |= set(range(int(a), int(b) + 1))
    log = traj["tool_log"]
    edits = [k for k, l in enumerate(log) if l["name"] == "apply_edit" and l["status"] == "ok"]
    last_edit = edits[-1] if edits else None
    seen_views, seen_text = [], set()
    first_text = traj["start"]["text"]
    given = set(int(x) for x in re.findall(r"Track (\d+) in tracking v0", first_text))     # lives in the first message (v2)
    out = []
    for k, l in enumerate(log):
        if l["name"] not in EV:
            continue
        lab = {"obs": l["obs"], "name": l["name"], "k": k}
        lab["failed"] = l["status"] != "ok"
        lab["cited"] = int(l["obs"][4:]) in cited
        lab["after_edit"] = last_edit is not None and k > edits[0]
        lab["changed"] = lab["after_edit"] and any(e > k for e in edits)
        if lab["failed"]:
            out.append(lab)
            continue
        vs = views(l)
        a = l["args"] if isinstance(l["args"], dict) else {}
        if l["name"] == "run_sam":          # a SAM2 mask is new information unless the same prompt was given before
            key = (l["name"], json.dumps(a, sort_keys=True))
            lab["repeat"] = key in seen_text
            seen_text.add(key)
            lab["overzoom"] = False
            lab["on_target"] = any(tf - 1 <= f <= tl + 1 and a0 - 10 <= tx <= a1 + 10 and b0 - 10 <= ty <= b1 + 10
                                   for (f, a0, b0, a1, b1, s, m) in vs for (tf, tl, tx, ty, _) in tg)
            lab["outside"] = any(not (f0 <= f <= f1) for (f, *_r) in vs)
            lab["frames"] = sorted({v[0] for v in vs})
        elif l["name"] in PICT:
            rep = [any(f == g and m == mm and a0 >= c0 - 5 and b0 >= d0 - 5 and a1 <= c1 + 5 and b1 <= d1 + 5 and ss >= 0.5 * s
                       for (g, c0, d0, c1, d1, ss, mm) in seen_views) for (f, a0, b0, a1, b1, s, m) in vs]
            lab["repeat"] = bool(vs) and all(rep)
            lab["overzoom"] = l["name"] == "zoom_in" and any(v[5] > 8 for v in vs)
            lab["on_target"] = any(tf - 1 <= f <= tl + 1 and a0 - 10 <= tx <= a1 + 10 and b0 - 10 <= ty <= b1 + 10
                                   for (f, a0, b0, a1, b1, s, m) in vs for (tf, tl, tx, ty, _) in tg)
            lab["outside"] = any(not (f0 <= f <= f1) or a0 < x0 - 20 or a1 > x1 + 20 or b0 < y0 - 20 or b1 > y1 + 20
                                 for (f, a0, b0, a1, b1, s, m) in vs)
            lab["frames"] = sorted({v[0] for v in vs})
            seen_views += vs
        else:
            key = (l["name"], json.dumps(a, sort_keys=True))
            subj = int(a.get("track_id")) if str(a.get("track_id", "")).isdigit() else None
            lab["repeat"] = key in seen_text or (l["name"] == "inspect_lineage" and subj in given)
            lab["overzoom"] = False
            named = set(int(x) for x in RX_TRACK.findall(l["text"]))
            if l["name"] == "inspect_motion":
                named |= set(int(i) for i in a.get("track_ids") or [] if str(i).isdigit())
            lab["on_target"] = bool(named & tids)
            lab["outside"] = l["name"] in ("inspect_lineage", "find_candidates") or \
                (l["name"] == "inspect_motion" and (int(a.get("start_frame", f0)) < f0 or int(a.get("end_frame", f1)) > f1))
            seen_text.add(key)
        lab["informative"] = not lab["repeat"] and not lab["overzoom"] and lab["on_target"]
        out.append(lab)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    report = {}
    for run in a.runs:
        trajs = [json.loads(p.read_text()) for p in sorted(run.glob("*/trajectory.json"))]
        trajs = [t for t in trajs if t["status"] == "finished"]
        tot, by_tool, per_ep = Counter(), defaultdict(Counter), []
        for t in trajs:
            labs = label(t)
            per_ep.append((t["case"]["id"], t["case"]["kind"], labs))
            for lab in labs:
                keys = ["calls"] + [k for k in ("failed", "repeat", "overzoom", "on_target", "outside", "after_edit", "changed",
                                                "cited", "informative") if lab.get(k)]
                if lab.get("after_edit") and not lab.get("changed"):
                    keys.append("verify_no_change")
                tot.update(keys)
                by_tool[lab["name"]].update(keys)
        n = tot["calls"] or 1
        print(f"\n== {run.name}: {len(trajs)} episodes, {tot['calls']} evidence calls")
        print("   " + ", ".join(f"{k} {tot[k]} ({100 * tot[k] / n:.0f}%)" for k in
                                ("failed", "repeat", "overzoom", "verify_no_change", "on_target", "outside", "informative", "cited")))
        for name, c in sorted(by_tool.items(), key=lambda kv: -kv[1]["calls"]):
            m = c["calls"] or 1
            print(f"   {name:16s} {c['calls']:4d}  informative {100 * c['informative'] / m:3.0f}%  repeat {100 * c['repeat'] / m:3.0f}%  "
                  f"failed {100 * c['failed'] / m:3.0f}%  on_target {100 * c['on_target'] / m:3.0f}%  outside {100 * c['outside'] / m:3.0f}%  "
                  f"verify_no_change {100 * c['verify_no_change'] / m:3.0f}%")
        report[run.name] = {"totals": dict(tot), "by_tool": {k: dict(v) for k, v in by_tool.items()},
                            "episodes": [{"case": cid, "kind": kind, "calls": labs} for cid, kind, labs in per_ep]}
    if a.out:
        a.out.write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
