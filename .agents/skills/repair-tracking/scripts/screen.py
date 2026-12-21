"""Screen a repair session for suspicious tracking events without making edits.

  python .agents/skills/repair-tracking/scripts/screen.py --movie RESULT_DIR [--border 1.5]

Reports:
1. Interior track ends and starts (beyond --border cell diameters from the frame edge), with nearby candidates and neighbor area changes.
2. Large single-frame jumps (above 3x p99 step and 12 px above frame median) with swap indicators.
3. Interior area spikes (above 2.5x or below 0.4x local track median).
4. Per-frame median field drift and global stage-jump frames.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from harness.config import Card


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--movie", required=True)
    p.add_argument("--border", type=float, default=1.5)
    p.add_argument("--limit", type=int, default=30)
    a = p.parse_args()
    d = Path(a.movie)
    m = json.loads((d / "refine" / "session.json").read_text())
    card = Card(m["card"])
    H, W = card.measured["image_shape"]
    dia, n = card.diameter, card.n_frames
    p99 = card.measured["step_px"]["p99"]
    fs = json.loads((Path(m["work"]) / "fs.json").read_text())
    tr = {}
    for f in sorted(fs, key=int):
        for i, v in fs[f].items():
            tr.setdefault(int(i), []).append((int(f), v[1], v[0], v[2]))
    at = {int(f): {int(i): (v[1], v[0], v[2]) for i, v in x.items()} for f, x in fs.items()}
    edge = lambda x, y: min(x, y, W - 1 - x, H - 1 - y)
    ends = {i: t[-1] for i, t in tr.items() if t[-1][0] < n - 1}
    starts = {i: t[0] for i, t in tr.items() if t[0][0] > 0}
    steps = {}
    for t in tr.values():
        for q, r in zip(t, t[1:]):
            if r[0] == q[0] + 1:
                steps.setdefault(r[0], []).append(float(np.hypot(r[1] - q[1], r[2] - q[2])))
    med = {f: float(np.median(v)) for f, v in steps.items()}

    print(f"{len(tr)} tracks, {n} frames, cell {dia:.0f} px, 99% step {p99} px")
    print(f"\n1. Ends/starts inside the field (over {a.border} diameters from the border):")
    rows = [("end", i, e) for i, e in ends.items() if edge(e[1], e[2]) >= a.border * dia] + \
           [("start", j, s) for j, s in starts.items() if edge(s[1], s[2]) >= a.border * dia]
    for kind, i, e in sorted(rows, key=lambda r: r[2][0]):
        f, x, y = e[0], e[1], e[2]
        others = sum(1 for k, q in ends.items() if k != i and abs(q[0] - f) <= 2) + \
                 sum(1 for k, q in starts.items() if k != i and abs(q[0] - f) <= 2)
        pool = starts if kind == "end" else ends
        cand = sorted((float(np.hypot(q[1] - x, q[2] - y)), k, q[0]) for k, q in pool.items()
                      if k != i and (0 < q[0] - f <= 40 if kind == "end" else 0 < f - q[0] <= 40))[:2]
        nb = sorted((float(np.hypot(v[0] - x, v[1] - y)), k) for k, v in at.get(f, {}).items() if k != i)[:1]
        nbs = ""
        if nb:
            dd, k = nb[0]
            g = f + 1 if kind == "end" else f - 1
            a0, a1 = at[f][k][2], at.get(g, {}).get(k, (0, 0, 0))[2]
            nbs = f"; nearest track {k} {dd:.0f} px, area {a0}->{a1} in frame {g}" + (" (GROWS)" if kind == "end" and a1 > 1.4 * a0 else "")
        print(f"  {kind:5s} {i:5d} at {f:3d} ({x:.0f},{y:.0f}), {len(tr[i])} frames; {others} other ends/starts within 2 frames; "
              f"candidates: {', '.join(f'{k}@{g} {dd:.0f}px' for dd, k, g in cand) or 'none'}{nbs}")

    print(f"\n2. Large steps (over {3 * p99:.0f} px and 12 px above frame median):")
    big = []
    for i, t in tr.items():
        for q, r in zip(t, t[1:]):
            if r[0] != q[0] + 1:
                continue
            s = float(np.hypot(r[1] - q[1], r[2] - q[2]))
            if s < 3 * p99 or s < med.get(r[0], 0) + 12:
                continue
            fl = [f"start {j}@{u[0]} at old place" for j, u in starts.items() if j != i and abs(u[0] - r[0]) <= 3 and np.hypot(u[1] - q[1], u[2] - q[2]) < 25]
            fl += [f"end {j}@{u[0]} at new place" for j, u in ends.items() if j != i and abs(u[0] - q[0]) <= 3 and np.hypot(u[1] - r[1], u[2] - r[2]) < 25]
            big.append((s, i, q, r, fl))
    for s, i, q, r, fl in sorted(big, key=lambda b: (-len(b[4]), -b[0]))[:a.limit]:
        print(f"  {i:5d} {q[0]}->{r[0]} {s:.0f} px ({q[1]:.0f},{q[2]:.0f})->({r[1]:.0f},{r[2]:.0f}) area {q[3]}->{r[3]}"
              + (f"  SWAP SIGN: {'; '.join(fl)}" if fl else ""))
    print(f"  ({len(big)} total; {sum(1 for b in big if b[4])} with swap sign)")

    print("\n3. Area spikes (runs over 2.5x or under 0.4x local track median):")
    runs = []
    for i, t in tr.items():
        ar = np.array([q[3] for q in t], float)
        bad = []
        for k in range(len(t)):
            ref = np.median(np.r_[ar[max(0, k - 5):k], ar[k + 1:k + 6]]) if len(t) > 1 else ar[k]
            inside = edge(t[k][1], t[k][2]) >= dia
            bad.append(inside and (ar[k] > 2.5 * ref and ar[k] > 40 or ar[k] < 0.4 * ref and ref > 40))
        k = 0
        while k < len(t):
            if bad[k]:
                k0 = k
                while k < len(t) and bad[k]:
                    k += 1
                runs.append((k - k0, i, t[k0][0], t[k - 1][0], int(ar[k0:k].max()), int(np.median(ar)), t[k0][1], t[k0][2]))
            k += 1
    for ln, i, f0, f1, mx, md, x, y in sorted(runs, reverse=True)[:a.limit]:
        print(f"  {i:5d} frames {f0}-{f1} ({ln}): up to {mx} px (track median {md}) at ({x:.0f},{y:.0f})")
    print(f"  ({len(runs)} runs in {len({r[1] for r in runs})} tracks)")

    base = float(np.median(list(med.values()))) if med else 0.0
    jumps = [(f, round(v, 1)) for f, v in sorted(med.items()) if v > max(3.0, 2 * base)]
    print(f"\n4. Field motion: median step {base:.1f} px/frame. Global jump frames: {jumps or 'none'}")


if __name__ == "__main__":
    main()
