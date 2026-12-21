"""Bacillus subtilis spore germination and outgrowth (Kunzmann et al., Medical Image Analysis 2026; Zenodo 21805068,
CC BY 4.0), bright field, 44 sequences in CTC layout -> the layout the harness reads, as data/ctc:

  <out>/<seq>/t###.tif                      the frame, uint16 as published (source <seq>/###.tif)
  <out>/<seq>_GT/SEG/man_seg###.tif         whole masks, the label is the track id (the source has TRA only; its TRA
  <out>/<seq>_GT/TRA/man_track###.tif       masks are whole cells, so SEG = TRA)
  <out>/<seq>_GT/TRA/man_track.txt          label, first frame, last frame, parent (as published)
  <out>/manifest.tsv                        the columns of data/moma/manifest.tsv plus condition and minutes per frame

  python scripts/data/import_bsub.py [data/bsub/source/dataset/dataset_b_subtilis] [data/bsub]

Checked before writing (2026-12-02): every table row matches the frames its label is drawn in, no label outside the
table, every daughter starts the frame after its mother's last frame. Conditions (record): high nutrient (LB, a frame
every 3 min, 49 frames: sequences 13-26), low nutrient (MSgg, every 4 min, 110-190 frames: the rest); 0.065 um per px.
The source's <seq>_OP (Omnipose retrained on this dataset) is not taken. Empty spore coats (crescents) are not cells
in the reference.
"""
import argparse, shutil
from collections import Counter
from pathlib import Path
import numpy as np, tifffile


def convert(src, out, seq):
    T = len(list((src / seq).glob("*.tif")))
    for d in (out / seq, out / f"{seq}_GT"):
        if d.exists():
            shutil.rmtree(d)
    for d in (out / seq, out / f"{seq}_GT" / "SEG", out / f"{seq}_GT" / "TRA"):
        d.mkdir(parents=True)
    areas, per_frame = [], []
    for t in range(T):
        a = tifffile.imread(src / seq / f"{t:03d}.tif")
        m = tifffile.imread(src / f"{seq}_GT" / "TRA" / f"man_track{t:03d}.tif").astype(np.uint16)
        assert m.shape == a.shape
        tifffile.imwrite(out / seq / f"t{t:03d}.tif", a)
        tifffile.imwrite(out / f"{seq}_GT" / "SEG" / f"man_seg{t:03d}.tif", m, compression="zlib")
        tifffile.imwrite(out / f"{seq}_GT" / "TRA" / f"man_track{t:03d}.tif", m, compression="zlib")
        ids, n = np.unique(m[m > 0], return_counts=True)
        areas += n.tolist(); per_frame.append(len(ids))
    txt = (src / f"{seq}_GT" / "TRA" / "man_track.txt").read_text()
    (out / f"{seq}_GT" / "TRA" / "man_track.txt").write_text(txt)
    tab = [list(map(int, l.split()[:4])) for l in txt.splitlines() if l.strip()]
    nk = Counter(p for *_, p in tab if p)
    high = 13 <= int(seq) <= 26
    h, w = a.shape
    return dict(sequence=seq, source=f"Zenodo21805068/{seq}", frames=T, height=h, width=w, dtype=str(a.dtype),
                tracks=len(tab), diameter_px=round(float(2 * np.sqrt(np.median(areas) / np.pi)), 1) if areas else 0,
                cells_per_frame=round(sum(per_frame) / T, 1), divisions=sum(1 for v in nk.values() if v >= 2),
                gap_links=sum(1 for v in nk.values() if v == 1), max_cells_per_frame=max(per_frame),
                condition="high nutrient (LB)" if high else "low nutrient (MSgg)", minutes_per_frame=3 if high else 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path, nargs="?", default=Path("data/bsub/source/dataset/dataset_b_subtilis"))
    p.add_argument("out", type=Path, nargs="?", default=Path("data/bsub"))
    a = p.parse_args()
    seqs = sorted(d.name for d in a.src.iterdir() if d.is_dir() and d.name.isdigit())
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(convert, [a.src] * len(seqs), [a.out] * len(seqs), seqs))
    with open(a.out / "manifest.tsv", "w") as f:
        f.write("\t".join(res[0]) + "\n")
        for r in res:
            f.write("\t".join(str(v) for v in r.values()) + "\n")
    print(f"{len(res)} sequences, {sum(r['frames'] for r in res)} frames, {sum(r['tracks'] for r in res)} tracks, "
          f"{sum(r['divisions'] for r in res)} divisions -> {a.out}")
