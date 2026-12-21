"""Pair interior track ends and starts in a repair session and render one inspect_frames sheet per pair.

  python .agents/skills/repair-tracking/scripts/interior_pairs.py --movie RESULT_DIR [--max-gap 12] [--max-dist 60] [--no-sheets]

Identifies global jump frames, matches remaining interior ends to starts by mutual nearest cost, and renders
review sheets via repair_cli.py without modifying the tracking.
"""
import argparse, json, subprocess, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--movie", required=True)
    p.add_argument("--max-gap", type=int, default=12)
    p.add_argument("--max-dist", type=float, default=60)
    p.add_argument("--no-sheets", action="store_true")
    a = p.parse_args()
    d = Path(a.movie)
    w = Path(json.loads((d / "refine" / "session.json").read_text())["work"])
    fs = {int(f): v for f, v in json.loads((w / "fs.json").read_text()).items()}
    n = max(fs) + 1
    H = max(v[0] for f in fs.values() for v in f.values())
    W = max(v[1] for f in fs.values() for v in f.values())
    tr = {}
    for f in sorted(fs):
        for i, v in fs[f].items():
            tr.setdefault(int(i), []).append((f, v[1], v[0], v[2]))
    areas = [v[2] for f in fs.values() for v in f.values()]
    diam = 2 * np.sqrt(np.median(areas) / np.pi)
    m = 1.5 * diam
    inside = lambda x, y: m < x < W - m and m < y < H - m
    ends = [(i, t[-1]) for i, t in tr.items() if t[-1][0] < n - 1 and inside(t[-1][1], t[-1][2])]
    starts = [(i, t[0]) for i, t in tr.items() if t[0][0] > 0 and inside(t[0][1], t[0][2])]
    ce, cs = Counter(e[1][0] for e in ends), Counter(s[1][0] for s in starts)
    jump = sorted({f for f, c in ce.items() if c >= 8} | {f - 1 for f, c in cs.items() if c >= 8})
    print(f"{len(tr)} tracks, {n} frames, cell {diam:.0f} px; interior ends {len(ends)}, starts {len(starts)}; jump frames {jump}")
    for f in jump:
        if f + 1 not in fs:
            continue
        A, B = fs[f], fs[f + 1]
        com = [t for t in A if t in B]
        st = np.array([[B[t][1] - A[t][1], B[t][0] - A[t][0]] for t in com])
        med = np.median(st, 0)
        ee = [t for t in A if t not in B]; ss = [t for t in B if t not in A]
        hit = sum(1 for e in ee if ss and min(np.hypot(B[s][1] - A[e][1] - med[0], B[s][0] - A[e][0] - med[1]) for s in ss) < 12)
        spread = np.median(np.hypot(*(st - med).T))
        print(f"  jump {f}->{f+1}: {len(com)} across, median step ({med[0]:.1f},{med[1]:.1f}), spread {spread:.1f} px; "
              f"{len(ee)} ends, {len(ss)} starts, {hit} ends match a start after median step")
    big = []
    for i, t in tr.items():
        ar = np.median([v[3] for v in t]); xs = np.array([v[1] for v in t]); ys = np.array([v[2] for v in t])
        if len(t) >= 20 and ar > 2.2 * np.median(areas) and np.hypot(np.ptp(xs), np.ptp(ys)) < 3 * diam:
            big.append(f"{i} (frames {t[0][0]}-{t[-1][0]}, {ar:.0f} px, within {np.hypot(np.ptp(xs), np.ptp(ys)):.0f} px "
                       f"at ({np.median(xs):.0f},{np.median(ys):.0f}))")
    print("large stationary tracks (possible debris): " + ("; ".join(big) if big else "none"))
    ends = [e for e in ends if e[1][0] not in jump]
    starts = [s for s in starts if s[1][0] - 1 not in jump]
    cand = []
    for i, e in ends:
        for j, s in starts:
            g = s[0] - e[0]
            if i == j or not (-3 <= g <= a.max_gap) or g == 0:
                continue
            dist = np.hypot(s[1] - e[1], s[2] - e[2])
            if dist <= a.max_dist:
                cand.append((dist + 3 * abs(g), i, j, e, s))
    cand.sort(key=lambda c: c[0])
    used_e, used_s, pairs = set(), set(), []
    for c in cand:
        if c[1] in used_e or c[2] in used_s:
            continue
        used_e.add(c[1]); used_s.add(c[2]); pairs.append(c)
    pairs.sort(key=lambda c: c[3][0])
    print(f"{len(pairs)} pairs; unpaired ends {sorted(i for i, _ in ends if i not in used_e)}; "
          f"unpaired starts {sorted(j for j, _ in starts if j not in used_s)}")
    for k, (cost, i, j, e, s) in enumerate(pairs, 1):
        dist = np.hypot(s[1] - e[1], s[2] - e[2])
        cx, cy = int((e[1] + s[1]) / 2), int((e[2] + s[2]) / 2)
        f0, f1 = max(0, min(e[0], s[0]) - 3), min(n - 1, max(e[0], s[0]) + 3)
        lab = f"P{k}: {i} ends {e[0]} ({e[1]:.0f},{e[2]:.0f}), {j} starts {s[0]} ({s[1]:.0f},{s[2]:.0f}), {dist:.0f} px"
        sheet = ""
        if not a.no_sheets:
            stride = max(1, -(-(f1 - f0 + 1) // 16))
            args = json.dumps({"center": [cx, cy], "start_frame": f0, "end_frame": f1, "stride": stride,
                               "roi_size": int(max(100, dist + 60))})
            r = subprocess.run([sys.executable, str(HERE / "repair_cli.py"), "call", "--movie", str(d), "inspect_frames",
                                args, "--note", lab], capture_output=True, text=True).stdout
            sheet = next((l.split()[1] for l in r.splitlines() if l.startswith("SHEET")), "(no sheet)")
        print(lab + (f"\n    {sheet}" if sheet else ""))


if __name__ == "__main__":
    main()
