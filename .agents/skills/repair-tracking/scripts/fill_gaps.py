"""Fill missing interior frames (gaps) inside tracks of a repair session with SAM 2 via repair_cli.py.

  python .agents/skills/repair-tracking/scripts/fill_gaps.py --movie RESULT_DIR [--tracks 41,94] [--dry]

Prompts SAM 2 on the last mask before each gap, propagates across the gap, and accepts frames whose area
is plausible, with less than 30% overlap on other tracks, and not overlapping another track's concurrent gap.
Inspect the filled frames afterwards; undo reverts any edit.
"""
import argparse, json, pickle, subprocess, sys
from pathlib import Path
import numpy as np, tifffile

HERE = Path(__file__).resolve().parent
PY = sys.executable


def cli(*a):
    r = subprocess.run([PY, str(HERE / "repair_cli.py"), *a], capture_output=True, text=True)
    return r.stdout + r.stderr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--movie", "--session", dest="movie", required=True, help="movie result folder initialized with repair_cli.py")
    p.add_argument("--tracks", default="")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    d = Path(a.movie)
    w = Path(json.loads((d / "refine" / "session.json").read_text())["work"])
    fs = json.loads((w / "fs.json").read_text())
    tr = {}
    for f in sorted(fs, key=int):
        for i, v in fs[f].items():
            tr.setdefault(int(i), []).append((int(f), v[1], v[0], v[2]))
    want = {int(x) for x in a.tracks.split(",") if x}
    every = [(i, x[0], y[0], x[3], y[3]) for i, t in sorted(tr.items()) for x, y in zip(t, t[1:]) if y[0] - x[0] > 1]
    gaps = [g for g in every if not want or g[0] in want]
    pos = {(i, f): (x, y) for i, t in tr.items() for f, x, y, _ in t}
    print(f"{len(gaps)} gaps, {sum(g[2] - g[1] - 1 for g in gaps)} frames")
    tot = 0
    for i, f0, f1, a0, a1 in gaps:
        lab = tifffile.imread(d / "SEG" / f"man_seg{f0:03d}.tif")
        ys, xs = np.nonzero(lab == i)
        box = [int(xs.min()) - 2, int(ys.min()) - 2, int(xs.max()) + 2, int(ys.max()) + 2]
        n = f1 - f0 - 1
        if a.dry:
            print(f"track {i}: frames {f0 + 1}-{f1 - 1} from frame {f0}, box {box}")
            continue
        out = cli("call", "--movie", str(d), "run_sam", json.dumps(
            {"frame": f0, "box": box, "points": [[float(xs.mean()), float(ys.mean())]], "propagate_forward": n}),
            "--focus", str(i), "--sheet", "0")
        name = next((w for w in out.split() if w.startswith("m") and w[1:].isdigit()), None)
        if not name:
            print(f"track {i} gap {f0 + 1}-{f1 - 1}: run_sam failed: {out.strip().splitlines()[-1]}")
            continue
        temp = pickle.loads((w / "temp.pkl").read_bytes())[name]
        lo, hi = 0.3 * min(a0, a1), 3 * max(a0, a1)
        take, skip = [], []
        for g in range(f0 + 1, f1):
            if g not in temp["frames"]:
                skip.append(f"{g} lost")
                continue
            y0, x0, m = temp["frames"][g]
            ar = int(m.sum())
            if not lo <= ar <= hi:
                skip.append(f"{g} area {ar}")
                continue
            lg = tifffile.imread(d / "SEG" / f"man_seg{g:03d}.tif")[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
            on = ((lg > 0) & (lg != i) & m).sum() / ar
            if on >= 0.3:
                skip.append(f"{g} {100 * on:.0f}% on others")
                continue
            hit = []
            for j, g0, g1, _, _ in every:
                if j != i and g0 < g < g1:
                    (xa, ya), (xb, yb) = pos[(j, g0)], pos[(j, g1)]
                    t = (g - g0) / (g1 - g0)
                    cy, cx = round(ya + t * (yb - ya)) - y0, round(xa + t * (xb - xa)) - x0
                    if 0 <= cy < m.shape[0] and 0 <= cx < m.shape[1] and m[cy, cx]:
                        hit.append(j)
            if hit:
                skip.append(f"{g} covers gap track {hit[0]}")
                continue
            take.append(g)
        msg = f"track {i} gap {f0 + 1}-{f1 - 1} ({n}): {name}, fill {len(take)}" + (f"; not: {', '.join(skip)}" if skip else "")
        if take:
            ed = [{"operation": "add_detection", "frame": g, "mask_id": name, "track_id": i} for g in take]
            r = cli("call", "--movie", str(d), "apply_edit", json.dumps({"edits": ed}), "--focus", str(i), "--sheet", "0",
                    "--note", f"fill_gaps.py: SAM2 from frame {f0}, frames {take[0]}-{take[-1]}")
            if "| ok]" not in r:
                msg += f"; EDIT FAILED: {r.strip().splitlines()[1] if len(r.strip().splitlines()) > 1 else r.strip()}"
            else:
                tot += len(take)
        print(msg, flush=True)
    print(f"filled {tot} frames")


if __name__ == "__main__":
    main()
