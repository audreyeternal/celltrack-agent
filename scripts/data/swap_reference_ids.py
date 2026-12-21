"""Correct an identity swap in a hand-annotated reference (CTC layout: <gt>/SEG/man_seg###.tif, <gt>/TRA/man_track###.tif,
<gt>/TRA/man_track.txt): from a frame on, two cells carry each other's label. The masks are not changed.

  python scripts/data/swap_reference_ids.py --gt data/complexeye/01_A3_GT --swap 94,432,343 --swap 36,72,234            # report only
  python scripts/data/swap_reference_ids.py --gt data/complexeye/01_A3_GT --swap 94,432,343 --swap 36,72,234 --apply --why "..."

--swap a,b,f: labels a and b are exchanged in every frame >= f. With --apply the original label images of the changed
frames and the original man_track.txt are first saved beside the folder (<gt>_before_<date>.npz, compressed), the change
is added to <gt>_corrections.json, and the files are rewritten (same dtype, uncompressed, as they were). A swap is its
own inverse: the same call takes it back. Neither cell may have a parent or daughters (not handled).

Whatever was computed against the reference before (cached findings, stored scores) is stale afterwards.
"""
import argparse, datetime, io, json, os
from pathlib import Path
import numpy as np, tifffile


def spans(track_dir, labels, n):
    """{label: [frames with a mask]} from the TRA images."""
    out = {l: [] for l in labels}
    for f in range(n):
        a = tifffile.imread(track_dir / f"man_track{f:03d}.tif")
        for l in labels:
            if (a == l).any():
                out[l].append(f)
    return out


def write(path, arr):
    tmp = path.with_suffix(".tmp")
    tifffile.imwrite(tmp, arr)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--swap", action="append", required=True, help="a,b,first_frame")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--why", default="")
    a = ap.parse_args()
    swaps = [tuple(int(v) for v in s.split(",")) for s in a.swap]
    n = len(list((a.gt / "SEG").glob("man_seg*.tif")))
    txt = a.gt / "TRA" / "man_track.txt"
    rows = {int(r[0]): [int(v) for v in r] for r in (l.split() for l in txt.read_text().splitlines() if l.strip())}
    labels = sorted({l for s in swaps for l in s[:2]})
    assert len(labels) == 2 * len(swaps), "a label appears in two swaps"
    for l in labels:
        assert l in rows, f"label {l} is not in man_track.txt"
        assert rows[l][3] == 0 and not any(r[3] == l for r in rows.values()), f"label {l} has a parent or daughters"
    lut_at = {}                       # frame -> {a: b, b: a, ...}
    for x, y, f0 in swaps:
        for f in range(f0, n):
            lut_at.setdefault(f, {}).update({x: y, y: x})
    changed, originals = [], {}
    for f in sorted(lut_at):
        for sub, pre in (("SEG", "man_seg"), ("TRA", "man_track")):
            p = a.gt / sub / f"{pre}{f:03d}.tif"
            arr = tifffile.imread(p)
            new = arr.copy()
            for x, y in lut_at[f].items():
                new[arr == x] = y
            if (new != arr).any():
                changed.append((p, new))
                originals[f"{sub}/{p.name}"] = arr
    before = spans(a.gt / "TRA", labels, n)
    after = {l: [] for l in labels}
    for l in labels:
        for f in before[l]:
            after[lut_at.get(f, {}).get(l, l)].append(f)
    new_rows = dict(rows)
    for l in labels:
        fr = sorted(after[l])
        assert fr, f"label {l} would have no mask left"
        new_rows[l] = [l, fr[0], fr[-1], 0]
        print(f"label {l}: frames {rows[l][1]}-{rows[l][2]} -> {fr[0]}-{fr[-1]}" + ("" if fr == list(range(fr[0], fr[-1] + 1)) else "  (with gaps)"))
    print(f"{len(changed)} label images change ({len(lut_at)} frames), swaps {swaps}")
    if not a.apply:
        print("report only; --apply writes")
        return
    day = datetime.date.today().strftime("%Y%m%d")
    bak = a.gt.parent / f"{a.gt.name}_before_{day}.npz"
    assert not bak.exists(), f"{bak} exists: a correction was already saved today; move it away first"
    buf = io.BytesIO()
    np.savez_compressed(buf, man_track_txt=np.array(txt.read_text()), **{k.replace("/", "__"): v for k, v in originals.items()})
    bak.write_bytes(buf.getvalue())
    for p, new in changed:
        write(p, new)
    tmp = txt.with_suffix(".tmp")
    tmp.write_text("".join(" ".join(map(str, new_rows[l])) + "\n" for l in rows))
    os.replace(tmp, txt)
    log = a.gt.parent / f"{a.gt.name}_corrections.json"
    hist = json.loads(log.read_text()) if log.exists() else []
    hist.append({"date": datetime.date.today().isoformat(), "swaps": [{"a": x, "b": y, "from_frame": f} for x, y, f in swaps],
                 "why": a.why, "originals": bak.name, "images_changed": len(changed)})
    log.write_text(json.dumps(hist, indent=1) + "\n")
    print(f"applied; originals in {bak}, log {log}")


if __name__ == "__main__":
    main()
