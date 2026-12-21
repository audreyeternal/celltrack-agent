"""Shared by the link_<method>.py scripts of this folder: read a sequence (frames + Cellpose-SAM label masks) and write a
tracking in the layout the harness and scripts/eval/collection_score.py read,

  <out>/SEG/man_seg###.tif, <out>/TRA/man_track###.tif   every mask relabelled with its track id (uint16)
  <out>/TRA/man_track.txt                                id, first frame, last frame, parent (0: none)
  <out>/baseline.json                                    method, version, settings, counts, run time

the same layout scripts/data/trackastra_ctc.py writes into <seq>_GT. Only numpy and tifffile, so every method's own
environment can import it.
"""
import json, time
from pathlib import Path
import numpy as np, tifffile

T0 = time.time()


def number(f):
    return int(f.stem[1:])


def read(frames, masks, images=True):
    """Frames t###.tif in numeric order (t1000 comes after t999) and their masks m###.tif. Returns files, images or
    None, masks as (T, H, W) arrays."""
    files = sorted(Path(frames).glob("t*.tif"), key=number)
    assert files, f"no t*.tif in {frames}"
    lab = np.stack([tifffile.imread(Path(masks) / f"m{f.stem[1:]}.tif") for f in files])
    img = np.stack([tifffile.imread(f) for f in files]) if images else None
    if img is not None and img.ndim == 4:      # RGB frames: the mean of the channels
        img = img.mean(-1).astype(np.float32)
    return files, img, lab


def diameter(lab):
    """The median equivalent diameter of the masks (px), read off the masks under review as harness.profile does."""
    areas = areas_of(lab)
    return float(np.sqrt(4 * np.median(areas) / np.pi)) if len(areas) else 0.0


def areas_of(lab):
    out = []
    for m in lab:
        c = np.bincount(m.ravel())[1:]
        out.append(c[c > 0])
    return np.concatenate(out) if out else np.zeros(0)


def write(out, labels, parent, meta):
    """labels: (T, H, W) or a list of frames whose values are track ids; parent: {id: parent id or 0}. The table is read
    off the label images: a track's first and last frame with a mask. A parent is kept only if it has masks and ends
    before the daughter starts (the challenge's layout); a track may lack a mask in frames between its first and last
    (a bridged gap), as in the harness's composed trackings."""
    out = Path(out)
    for d in (out / "SEG", out / "TRA"):
        d.mkdir(parents=True, exist_ok=True)
    first, last = {}, {}
    for t, m in enumerate(labels):
        m = np.asarray(m)
        assert m.max(initial=0) < 65536, "more than 65535 track ids"
        m = m.astype(np.uint16)
        for i in np.unique(m):
            if i:
                first.setdefault(int(i), t); last[int(i)] = t
        tifffile.imwrite(out / "SEG" / f"man_seg{t:03d}.tif", m, compression="zlib")
        tifffile.imwrite(out / "TRA" / f"man_track{t:03d}.tif", m, compression="zlib")
    rows, kids = [], {}
    for i in sorted(first):
        q = int(parent.get(i, 0) or 0)
        if q not in first or last[q] >= first[i]:
            q = 0
        if q:
            kids[q] = kids.get(q, 0) + 1
        rows.append((i, first[i], last[i], q))
    (out / "TRA" / "man_track.txt").write_text("".join(f"{i} {b} {e} {q}\n" for i, b, e, q in rows))
    meta = {**meta, "frames": len(first) and max(last.values()) + 1, "tracks": len(rows),
            "divisions": sum(1 for n in kids.values() if n >= 2), "one_child_parents": sum(1 for n in kids.values() if n == 1),
            "seconds": round(time.time() - T0, 1)}
    (out / "baseline.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"{meta['method']}: {meta['tracks']} tracks, {meta['divisions']} divisions, {meta['seconds']} s -> {out}", flush=True)


def args(doc):
    import argparse
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, required=True, help="raw frames t###.tif")
    p.add_argument("--masks", type=Path, required=True, help="label images m###.tif (Cellpose-SAM)")
    p.add_argument("--out", type=Path, required=True, help="the tracking's folder (gets SEG, TRA, baseline.json)")
    p.add_argument("--divides", choices=("true", "false"), required=True, help="do these cells divide (the split's column)")
    p.add_argument("--mode", default=None, help="a method's variant (trackastra: greedy, greedy_nodiv, ilp)")
    p.add_argument("--workers", type=int, default=8)
    return p
