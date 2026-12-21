"""Pair nearby track fragments into chains for visual review or batch linking via repair_cli.py.

  python .agents/skills/repair-tracking/scripts/edge_chains.py --movie RESULT_DIR
  python .agents/skills/repair-tracking/scripts/edge_chains.py --movie RESULT_DIR --link 1-301-388,26-366 [--note why]
"""
import argparse, json, math, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable


def cli(*a):
    r = subprocess.run([PY, str(HERE / "repair_cli.py"), *a], capture_output=True, text=True)
    return r.stdout + r.stderr


def tracks(d):
    w = Path(json.loads((d / "refine" / "session.json").read_text())["work"])
    fs = json.loads((w / "fs.json").read_text())
    tr = {}
    for f in sorted(fs, key=int):
        for i, v in fs[f].items():
            tr.setdefault(int(i), []).append((int(f), v[1], v[0], v[2]))
    return tr, int(max(fs, key=int)) + 1


def chains(tr, n, radius, gap):
    ends = {i: t[-1] for i, t in tr.items() if t[-1][0] < n - 1}
    starts = {i: t[0] for i, t in tr.items() if t[0][0] > 0}
    cand = []
    for i, e in ends.items():
        for j, s in starts.items():
            dt, dd = s[0] - e[0], float(np.hypot(s[1] - e[1], s[2] - e[2]))
            if j != i and 0 < dt <= gap and dd < radius:
                cand.append((dd + 0.5 * dt, i, j, dt, dd))
    cand.sort()
    used_e, used_s, pairs = set(), set(), {}
    for c, i, j, dt, dd in cand:
        if i in used_e or j in used_s:
            continue
        alt = any((x[1] == i) != (x[2] == j) and x[0] < 1.5 * c + 5 for x in cand)
        pairs[i] = (j, dt, dd, alt)
        used_e.add(i)
        used_s.add(j)
    prv = {j: i for i, (j, *_) in pairs.items()}
    out = []
    for h in sorted(set(pairs) - set(prv)):
        ch = [h]
        while ch[-1] in pairs:
            ch.append(pairs[ch[-1]][0])
        out.append(ch)
    return out, pairs, len(ends), len(starts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--movie", required=True)
    p.add_argument("--radius", type=float, default=35)
    p.add_argument("--gap", type=int, default=40)
    p.add_argument("--no-sheets", action="store_true")
    p.add_argument("--link", default="", help="chains to link, e.g. 1-301-388,26-366")
    p.add_argument("--note", default="track fragments verified on inspect_frames sheet")
    a = p.parse_args()
    d = Path(a.movie)
    if a.link:
        for s in a.link.split(","):
            ch = [int(x) for x in s.split("-")]
            ed = [{"operation": "link_tracks", "source_track": ch[0], "target_track": j} for j in ch[1:]]
            r = cli("call", "--movie", str(d), "apply_edit", json.dumps({"edits": ed}), "--focus", str(ch[0]), "--sheet", "0",
                    "--note", f"{a.note}: {s}")
            saved = [l for l in r.splitlines() if l.startswith("Saved")]
            print(s, saved[0] if saved and "| ok]" in r else "FAILED: " + r.strip()[-300:], flush=True)
        return
    tr, n = tracks(d)
    out, pairs, ne, ns = chains(tr, n, a.radius, a.gap)
    print(f"{len(tr)} tracks; {ne} ends before the last frame, {ns} starts after frame 0; {len(pairs)} pairs in {len(out)} chains")
    for ch in out:
        e = tr[ch[0]][-1]
        steps = ", ".join(f"{j} (gap {pairs[i][1]}, {pairs[i][2]:.0f} px{', ALT' if pairs[i][3] else ''})" for i, j in zip(ch, ch[1:]))
        line = f"{'-'.join(map(str, ch))}: {ch[0]} ends at {e[0]} ({e[1]:.0f},{e[2]:.0f}) -> {steps}"
        if not a.no_sheets:
            f0, f1 = max(0, tr[ch[0]][-1][0] - 3), min(n - 1, tr[ch[-1]][0][0] + 3)
            pts = [tr[ch[0]][-1]] + [tr[j][0] for j in ch[1:]]
            args = {"start_frame": f0, "end_frame": f1, "stride": max(1, math.ceil((f1 - f0 + 1) / 16)),
                    "center": [round(float(np.mean([q[1] for q in pts]))), round(float(np.mean([q[2] for q in pts])))], "roi_size": 100}
            r = cli("call", "--movie", str(d), "inspect_frames", json.dumps(args), "--focus", ",".join(map(str, ch)))
            sh = [l.split()[-1] for l in r.splitlines() if l.startswith("SHEET")]
            line += f"\n    frames {f0}-{f1}: {sh[0] if sh else 'NO SHEET ' + r.strip()[-200:]}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
