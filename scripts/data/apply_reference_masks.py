"""Put reviewed mask changes into a hand-annotated reference (CTC layout: <gt>/SEG/man_seg###.tif,
<gt>/TRA/man_track###.tif, <gt>/TRA/man_track.txt), 2026-11-26.

A patch is an .npz with `meta` (JSON: x0, y0, w, h, swaps_after [[a, b, first_frame], ...]) and one array `f<frame>` per
changed frame: the proposed SEG labels of the crop [y0:y0+h, x0:x0+w]. Pixels where the patch differs from the current
SEG are written; then labels a/b are exchanged in every frame >= first_frame (SEG and TRA), as swap_reference_ids.py
does. TRA markers of every label whose SEG mask changed in a frame are redrawn the way the reference draws them (3x3
square at the rounded centroid, kept inside the mask), and man_track.txt gets the new first/last frames of the touched
labels (parents unchanged; a touched label may not have a parent or daughters).

  python scripts/data/apply_reference_masks.py --gt data/complexeye/04_G8_GT --patch a.npz --patch b.npz            # report
  python scripts/data/apply_reference_masks.py --gt data/complexeye/04_G8_GT --patch a.npz --apply --tag masks --why "..."

With --apply the original images of every changed frame and the original man_track.txt are saved beside the folder
(<gt>_before_<date>_<tag>.npz), the patches are copied into it too, and the change is added to <gt>_corrections.json.
Whatever was computed against the reference before (cached findings, stored scores) is stale afterwards.
"""
import argparse, datetime, io, json, os
from pathlib import Path
import numpy as np, tifffile


def write(path, arr):
    tmp = path.with_suffix(".tmp")
    tifffile.imwrite(tmp, arr)
    os.replace(tmp, path)


def marker(seg, i):
    """The reference's tracking marker of label i: 3x3 at the rounded centroid, inside the mask."""
    m = seg == i
    ys, xs = np.nonzero(m)
    out = np.zeros_like(m)
    if not len(ys):
        return out
    cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    if not m[cy, cx]:                                   # centroid outside a bent mask: nearest mask pixel
        k = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)
        cy, cx = int(ys[k]), int(xs[k])
    out[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = True
    return out & m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--patch", type=Path, action="append", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--tag", default="masks")
    ap.add_argument("--why", default="")
    a = ap.parse_args()
    n = len(list((a.gt / "SEG").glob("man_seg*.tif")))
    txt = a.gt / "TRA" / "man_track.txt"
    rows = {int(r[0]): [int(v) for v in r] for r in (l.split() for l in txt.read_text().splitlines() if l.strip())}
    seg = {}; tra = {}
    def S(f):
        if f not in seg:
            seg[f] = tifffile.imread(a.gt / "SEG" / f"man_seg{f:03d}.tif"); tra[f] = tifffile.imread(a.gt / "TRA" / f"man_track{f:03d}.tif")
        return seg[f]
    new_seg, touched = {}, {}                          # frame -> array; frame -> labels whose mask changed
    swaps = []
    for p in a.patch:
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        x0, y0, w, h = meta["x0"], meta["y0"], meta["w"], meta["h"]
        for k in z.files:
            if not k.startswith("f"):
                continue
            f = int(k[1:]); cur = new_seg.get(f, S(f)).copy()
            crop = cur[y0:y0 + h, x0:x0 + w]
            d = z[k] != crop
            ids = set(np.unique(crop[d]).tolist()) | set(np.unique(z[k][d]).tolist())
            crop[d] = z[k][d]
            new_seg[f] = cur
            touched.setdefault(f, set()).update(i for i in ids if i)
            print(f"{p.name}: frame {f}: {int(d.sum())} px, labels {sorted(i for i in ids if i)}")
        swaps += [tuple(s) for s in meta.get("swaps_after", [])]
    swaps = sorted(set(swaps))
    lut_at = {}
    for x, y, f0 in swaps:
        for f in range(f0, n):
            lut_at.setdefault(f, {}).update({x: y, y: x})
    labels = set().union(*touched.values()) | {l for s in swaps for l in s[:2]}
    for l in labels:
        if l in rows:
            assert rows[l][3] == 0 and not any(r[3] == l for r in rows.values()), f"label {l} has a parent or daughters"
    out_seg, out_tra = {}, {}
    for f in sorted(set(new_seg) | set(lut_at)):
        s0 = S(f); t0 = tra[f]
        s1 = new_seg.get(f, s0).copy(); t1 = t0.copy()
        for l in touched.get(f, ()):                    # redraw markers of labels whose mask changed
            t1[t1 == l] = 0
            t1[marker(s1, l)] = l
        if f in lut_at:
            s2, t2 = s1.copy(), t1.copy()
            for x, y in lut_at[f].items():
                s2[s1 == x] = y; t2[t1 == x] = y
            s1, t1 = s2, t2
        if (s1 != s0).any():
            out_seg[f] = s1
        if (t1 != t0).any():
            out_tra[f] = t1
    span = {}
    for l in labels:
        fr = []
        for f in range(n):
            t = out_tra.get(f)
            if t is None:
                t = tra[f] if f in tra else tifffile.imread(a.gt / "TRA" / f"man_track{f:03d}.tif")
            if (t == l).any():
                fr.append(f)
        span[l] = fr
    new_rows = dict(rows)
    for l in sorted(labels):
        fr = span[l]
        old = rows.get(l)
        if fr:
            new_rows[l] = [l, fr[0], fr[-1], old[3] if old else 0]
        elif l in new_rows:
            del new_rows[l]
        gaps = fr and fr != list(range(fr[0], fr[-1] + 1))
        print(f"label {l}: {f'{old[1]}-{old[2]}' if old else 'new'} -> {f'{fr[0]}-{fr[-1]}' if fr else 'gone'}" + ("  (with gaps)" if gaps else ""))
    print(f"{len(out_seg)} SEG and {len(out_tra)} TRA images change; swaps {swaps}")
    if not a.apply:
        print("report only; --apply writes")
        return
    day = datetime.date.today().strftime("%Y%m%d")
    bak = a.gt.parent / f"{a.gt.name}_before_{day}_{a.tag}.npz"
    assert not bak.exists(), f"{bak} exists"
    buf = io.BytesIO()
    orig = {f"SEG__man_seg{f:03d}.tif": S(f) for f in out_seg}
    orig.update({f"TRA__man_track{f:03d}.tif": tra[f] for f in out_tra})
    patches = {f"patch__{p.stem}__{k}": np.load(p)[k] for p in a.patch for k in np.load(p).files}
    np.savez_compressed(buf, man_track_txt=np.array(txt.read_text()), **orig, **patches)
    bak.write_bytes(buf.getvalue())
    for f, arr in out_seg.items():
        write(a.gt / "SEG" / f"man_seg{f:03d}.tif", arr)
    for f, arr in out_tra.items():
        write(a.gt / "TRA" / f"man_track{f:03d}.tif", arr)
    tmp = txt.with_suffix(".tmp")
    order = [l for l in rows if l in new_rows] + sorted(l for l in new_rows if l not in rows)
    tmp.write_text("".join(" ".join(map(str, new_rows[l])) + "\n" for l in order))
    os.replace(tmp, txt)
    log = a.gt.parent / f"{a.gt.name}_corrections.json"
    hist = json.loads(log.read_text()) if log.exists() else []
    hist.append({"date": datetime.date.today().isoformat(), "kind": "masks", "patches": [p.name for p in a.patch],
                 "frames": sorted(out_seg), "swaps": [{"a": x, "b": y, "from_frame": f} for x, y, f in swaps],
                 "why": a.why, "originals": bak.name, "seg_images_changed": len(out_seg), "tra_images_changed": len(out_tra)})
    log.write_text(json.dumps(hist, indent=1) + "\n")
    print(f"applied; originals in {bak}, log {log}")


if __name__ == "__main__":
    main()
