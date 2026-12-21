"""Import annotated Cell Tracking Challenge sequences (<seq>/t####.tif and
<seq>_GT/{SEG/man_seg####.tif, TRA/man_track####.tif, TRA/man_track.txt}) into the layout the harness reads:
<out>/<seq>/t###.tif and <out>/<seq>_GT/{SEG,TRA} with frame numbers written {t:03d} (four digits from frame 1000 on).

  python scripts/data/import_ctc.py <src_ctc_dir> data/ctc [--only <seq> ...]

Pixels and ids stay as they are (SEG: one label per cell, the label is the track id; TRA: 3x3 markers); the label
images are written zlib-compressed, the frames copied. An existing <seq>_GT is replaced. --side-files also copies
auxiliary metadata files to <out>/ctc_meta/. <out>/manifest.tsv gets one row per sequence:
  divisions                    parents with two or more daughters
  gap_links                    parents with one child: one cell under two ids (frames without a mask in between, or a
                               mother whose other daughter is not in the image)
  born_inside_without_parent   tracks that start after frame 0, further than two cell diameters from the image edge,
                               without a parent: cells the annotation picks up late or daughters without a mother
"""
import argparse, json, re, shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, tifffile


def frame_of(path, prefix):
    return int(re.fullmatch(prefix + r"(\d+)", path.stem).group(1))


def convert(job):
    src, out, seq, source, side_files = job
    gt_src, gt = src / f"{seq}_GT", out / f"{seq}_GT"
    raw = sorted((src / seq).glob("t*.tif"), key=lambda f: frame_of(f, "t"))
    seg = sorted((gt_src / "SEG").glob("man_seg*.tif"), key=lambda f: frame_of(f, "man_seg"))
    tra = sorted((gt_src / "TRA").glob("man_track*.tif"), key=lambda f: frame_of(f, "man_track"))
    T = len(raw)
    assert len(seg) == T and len(tra) == T, (seq, T, len(seg), len(tra))
    assert [frame_of(f, "t") for f in raw] == list(range(T)), f"{seq}: frames are not 0..{T - 1}"
    tracks = [tuple(map(int, l.split())) for l in (gt_src / "TRA" / "man_track.txt").read_text().split("\n") if l.strip()]
    if gt.exists():
        shutil.rmtree(gt)
    for d in (out / seq, gt / "SEG", gt / "TRA"):
        d.mkdir(parents=True, exist_ok=True)
    first = {i: b for i, b, _, _ in tracks}
    areas, n_cells, born, seen = [], 0, {}, set()
    for t in range(T):
        shutil.copyfile(raw[t], out / seq / f"t{t:03d}.tif")
        lab = tifffile.imread(seg[t])
        tifffile.imwrite(gt / "SEG" / f"man_seg{t:03d}.tif", lab, compression="zlib")
        tifffile.imwrite(gt / "TRA" / f"man_track{t:03d}.tif", tifffile.imread(tra[t]), compression="zlib")
        ids, inv, n = np.unique(lab.ravel(), return_inverse=True, return_counts=True)
        ys, xs = np.indices(lab.shape)
        cy, cx = np.bincount(inv, ys.ravel()) / n, np.bincount(inv, xs.ravel()) / n
        for k, i in enumerate(ids.tolist()):
            if i:
                areas.append(int(n[k])); n_cells += 1; seen.add(i)
                assert i in first and first[i] <= t, f"{seq}: label {i} at t{t} is not a track of man_track.txt alive there"
                if first[i] == t:
                    born[i] = (cy[k], cx[k])
    assert seen == set(first), f"{seq}: tracks without a mask: {sorted(set(first) - seen)[:5]}"
    (gt / "TRA" / "man_track.txt").write_text("".join(f"{i} {b} {e} {p}\n" for i, b, e, p in tracks))
    if side_files:
        for f in gt_src.iterdir():
            if f.name not in ("SEG", "TRA"):
                (shutil.copytree if f.is_dir() else shutil.copy2)(f, gt / f.name)
    img = tifffile.imread(raw[0])
    h, w = img.shape
    d = 2 * np.sqrt(np.median(areas) / np.pi)
    kids = Counter(p for *_, p in tracks if p)
    inner = sum(1 for i, b, _, p in tracks if b > 0 and not p and min(born[i][0], born[i][1], h - 1 - born[i][0], w - 1 - born[i][1]) > 2 * d)
    return dict(sequence=seq, source=source, frames=T, height=h, width=w, dtype=str(img.dtype), tracks=len(tracks),
                diameter_px=round(float(d), 1), cells_per_frame=round(n_cells / T, 1),
                divisions=sum(1 for n in kids.values() if n >= 2), gap_links=sum(1 for n in kids.values() if n == 1),
                born_inside_without_parent=inner)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", nargs="*", help="sequence names")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--side-files", action="store_true",
                   help="also copy the other entries of each <seq>_GT and the collection's own files (-> <out>/hang_ctc_meta/)")
    a = p.parse_args()
    log = a.src / "convert_log.json"                 # which version of the annotation each sequence was made from
    source = {r["set"]: Path(r["source"]).name for r in json.loads(log.read_text())} if log.exists() else {}
    seqs = sorted(d.name[:-3] for d in a.src.glob("*_GT") if (a.src / d.name[:-3]).is_dir())
    if a.only:
        seqs = [s for s in seqs if s in a.only]
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(convert, [(a.src, a.out, s, source.get(s, ""), a.side_files) for s in seqs]))
    if a.side_files:
        (a.out / "hang_ctc_meta").mkdir(exist_ok=True)
        for f in a.src.iterdir():
            if f.is_file():
                shutil.copy2(f, a.out / "hang_ctc_meta" / f.name)
    man, old = a.out / "manifest.tsv", {}
    if man.exists():
        head, *lines = man.read_text().strip().split("\n")
        if head.split("\t") == list(res[0]):
            old = {l.split("\t")[0]: l for l in lines}
    for r in res:
        old[r["sequence"]] = "\t".join(str(v) for v in r.values())
        print(r, flush=True)
    man.write_text("\t".join(res[0]) + "\n" + "\n".join(old[k] for k in sorted(old)) + "\n")
