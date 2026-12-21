"""Profile a sequence: cell sizes, motion, track structure, NN ambiguity (L1).

  python -m harness.profile <data_dir> <out_dir> [sequence=04_G8] [--images <dir in data_dir>] [--write-card cards/<collection>/<name>.yaml]

With --write-card, the measured block of that dataset card is written (a new card gets a template for the facts a
person has to fill in).
"""
import sys, json
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor

from . import config as cfg

seq = gt = None  # set by main(); frame_stats() runs in forked workers, which inherit them


def frame_stats(t):
    tra = tifffile.imread(gt / "TRA" / f"man_track{t:03d}.tif")
    seg = tifffile.imread(gt / "SEG" / f"man_seg{t:03d}.tif")
    img = tifffile.imread(seq / f"t{t:03d}.tif")
    ids = np.unique(tra); ids = ids[ids > 0]
    com = ndimage.center_of_mass(np.ones_like(tra), tra, ids)
    area = ndimage.sum(np.ones_like(tra), tra, ids)
    sids = np.unique(seg); sids = sids[sids > 0]
    # how SEG labels relate to TRA labels
    fg_agree = ((seg > 0) == (tra > 0)).mean()
    same_ids = set(sids.tolist()) == set(ids.tolist())
    # fragmented TRA labels (one id, >1 connected components)
    frag = 0
    objs = ndimage.find_objects(tra)
    for i in ids:
        sl = objs[i - 1]
        if sl is None: continue
        _, n = ndimage.label(tra[sl] == i)
        frag += n > 1
    return t, ids.tolist(), [list(c) for c in com], area.tolist(), len(sids), fg_agree, same_ids, int(frag), float(img.mean()), float(img.std())


def main():
    global seq, gt
    cfg.use_argv()
    argv = sys.argv[1:]
    card_path = None
    if "--write-card" in argv:
        k = argv.index("--write-card")
        card_path = Path(argv[k + 1])
        del argv[k:k + 2]
    images = None
    if "--images" in argv:
        k = argv.index("--images")
        images = argv[k + 1]
        del argv[k:k + 2]
    root = Path(argv[0])
    SEQ = argv[2] if len(argv) > 2 else "04_G8"
    seq, gt = root / (images or SEQ), root / f"{SEQ}_GT"
    T = len(list(seq.glob("t*.tif")))
    with ProcessPoolExecutor(32) as ex:
        res = sorted(ex.map(frame_stats, range(T)), key=lambda r: r[0])

    pos = {}
    areas = []
    for t, ids, com, area, nseg, fga, same, frag, m, s in res:
        for i, c, a in zip(ids, com, area):
            pos[(t, i)] = np.array(c)
        areas += area
    ncell = [len(r[1]) for r in res]
    print(f"frames={T} cells/frame mean={np.mean(ncell):.1f} min={min(ncell)} max={max(ncell)}")
    print(f"area px: median={np.median(areas):.0f} p5={np.percentile(areas,5):.0f} p95={np.percentile(areas,95):.0f}  eq.diam median={2*np.sqrt(np.median(areas)/np.pi):.1f}px")
    print(f"SEG vs TRA: fg agreement mean={np.mean([r[5] for r in res]):.4f}, same id set in {sum(r[6] for r in res)}/{T} frames, SEG count mean={np.mean([r[4] for r in res]):.1f}")
    print(f"fragmented TRA labels (multi-component) total={sum(r[7] for r in res)}")
    print(f"intensity mean range {min(r[8] for r in res):.1f}-{max(r[8] for r in res):.1f}")

    # lineage
    lines = [list(map(int, l.split())) for l in (gt / "TRA" / "man_track.txt").read_text().split("\n") if l.strip()]
    L = {l[0]: l[1:] for l in lines}
    lens = np.array([e - b + 1 for b, e, p in L.values()])
    parents = [p for b, e, p in L.values() if p > 0]
    from collections import Counter
    pc = Counter(parents)
    print(f"tracks={len(L)} len median={np.median(lens):.0f} full-length={np.sum(lens==T)} short(<=5)={np.sum(lens<=5)} (<=1)={np.sum(lens<=1)}")
    print(f"tracks with parent={len(parents)}, parents={len(pc)}, children/parent={Counter(pc.values())}")
    starts = Counter(b for b, e, p in L.values() if b > 0)
    ends = Counter(e for b, e, p in L.values() if e < T - 1)
    print(f"track starts after t0: {sum(starts.values())}, track ends before last: {sum(ends.values())}")
    # gaps: a label id that is present in its range? check track consistency
    missing = 0
    for lab, (b, e, p) in L.items():
        for t in (b, e):
            if (t, lab) not in pos: missing += 1
    print(f"track endpoints missing from masks: {missing}")

    # displacement and NN ambiguity
    disp, ratio, amb = [], [], 0
    tot = 0
    for t in range(T - 1):
        ids1 = [i for (tt, i) in pos if tt == t + 1]
        if not ids1: continue
        P1 = np.array([pos[(t + 1, i)] for i in ids1])
        tree = cKDTree(P1)
        for (tt, i), p in pos.items():
            if tt != t or (t + 1, i) not in pos: continue
            d = np.linalg.norm(pos[(t + 1, i)] - p)
            disp.append(d)
            dd, jj = tree.query(p, k=2)
            tot += 1
            nn_correct = ids1[jj[0]] == i
            if not nn_correct: amb += 1
            ratio.append(dd[0] / max(dd[1], 1e-6))
    disp = np.array(disp)
    print(f"continuation links={tot}; displacement px: median={np.median(disp):.1f} p90={np.percentile(disp,90):.1f} p99={np.percentile(disp,99):.1f} max={disp.max():.1f}")
    print(f"nearest-centroid wrong on {amb}/{tot} = {amb/tot:.3%} of existing links")
    nn_dist = []
    for t in range(0, T, 20):
        P = np.array([pos[k] for k in pos if k[0] == t])
        if len(P) < 2:      # a frame with one cell or none has no neighbour spacing
            continue
        d, _ = cKDTree(P).query(P, k=2)
        nn_dist += d[:, 1].tolist()
    print(f"nearest-neighbour spacing within frame: median={np.median(nn_dist):.1f}px p10={np.percentile(nn_dist,10):.1f}")
    json.dump({"disp": disp.tolist()}, open(Path(argv[1]) / "disp.json", "w"))
    if card_path:
        shape = tifffile.imread(gt / "SEG" / "man_seg000.tif").shape
        diam = 2 * np.sqrt(np.median(areas) / np.pi)
        edge = lambda c: min(c[0], c[1], shape[0] - 1 - c[0], shape[1] - 1 - c[1]) <= 2 * diam
        ends = [pos[(b, lab)] for lab, (b, e, p) in L.items() if b > 0 and (b, lab) in pos] + \
               [pos[(e, lab)] for lab, (b, e, p) in L.items() if e < T - 1 and (e, lab) in pos]
        write_card(card_path, root, SEQ, images or SEQ, {
            "image_shape": list(shape), "n_frames": T,
            "cell_area_px": {k: int(np.percentile(areas, q)) for k, q in (("median", 50), ("p5", 5), ("p95", 95))},
            "diameter_px": round(float(diam), 1),
            "step_px": {k: round(float(np.percentile(disp, q)), 2) for k, q in (("median", 50), ("p90", 90), ("p99", 99))},
            "frames_per_diameter": round(float(diam / np.median(disp)), 2),
            "cells_per_frame": round(float(np.mean(ncell)), 1),
            "nn_px": round(float(np.median(nn_dist)), 1),
            "border_fraction": round(float(np.mean([edge(c) for c in ends])), 3) if ends else None,
            "tracks_with_parent": len(parents),
        })


CARD_TEMPLATE = """# Dataset card (L1): facts about one sequence. 'measured' is written by harness.profile --write-card;
# everything else a person fills in. Paths are relative to the project root.
name: {seq}
dataset: TODO
paths:
  data: {data}
  images: {images}                # raw frames: <data>/<images>/t###.tif
  sequence: {seq}             # the tracking under review: <data>/<seq>_GT/ masks and tracks
  reference: null             # a hand-corrected version of the same movie, if there is one
  workspace: work/wells/{seq}    # the screen's queue and caches of this sequence
  render_root: work/wells/{seq}/render   # CTC layout the renderer reads (made on first use)
measured:
human:
  cell_type: TODO             # e.g. primary immune cells
  instrument: TODO            # e.g. ComplexEye array microscope
  modality: TODO              # brightfield | fluorescence | ...
  divides: TODO               # true | false
  shape_stable: TODO          # false when shapes change a lot between frames
  debris: TODO                # none | occasional | common
  priorities: TODO            # which errors matter (e.g. centroid and identity only)
"""


def write_card(path, data, seq, images, measured):
    """Write the measured block into a card, creating the card from the template if it does not exist."""
    import re, yaml
    from harness import ROOT
    if not path.exists():
        try:
            rel = data.resolve().relative_to(ROOT)
        except ValueError:
            rel = data.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CARD_TEMPLATE.format(seq=seq, data=rel, images=images))
    block = "measured:\n" + "".join(f"  {line}\n" for line in yaml.safe_dump(measured, sort_keys=False, default_flow_style=None).splitlines())
    text = path.read_text()
    text = re.sub(r"^measured:\n(?:[ #].*\n|\n)*", block, text, count=1, flags=re.M)
    path.write_text(text)
    print(f"measured block -> {path}")


if __name__ == "__main__":
    main()
