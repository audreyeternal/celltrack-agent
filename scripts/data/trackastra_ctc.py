"""Link Cellpose-SAM masks (scripts/data/cpsam_segment.py) with Trackastra into a tracker output in the CTC layout the
harness reads, for a well that has only a hand annotation: <out>/<seq>_GT/{SEG,TRA}/ with man_track.txt (<out>: --out,
default <data>). The raw frames stay in <data>/<well>/ (the card's paths.images); the annotation is the card's reference.

  python scripts/data/trackastra_ctc.py data/complexeye 17_C8 data/complexeye/17_C8c_cpsam 17_C8c [--mode greedy_nodiv]
"""
import argparse
from pathlib import Path
import numpy as np, tifffile
from trackastra.model import Trackastra
from trackastra.tracking.utils import graph_to_ctc

p = argparse.ArgumentParser()
p.add_argument("data", type=Path)
p.add_argument("well", help="raw frames: <data>/<well>/t###.tif")
p.add_argument("masks", type=Path, help="m###.tif label images")
p.add_argument("sequence", help="name of the tracker output, e.g. 17_C8c")
p.add_argument("--mode", default="greedy_nodiv", choices=("greedy_nodiv", "greedy", "ilp"))
p.add_argument("--out", type=Path, default=None, help="where <seq>_GT goes (default: <data>)")
p.add_argument("--model", default="general_2d",
               help="pretrained name, or a folder from Trackastra's train.py (model.pt + train_config.yaml)")
a = p.parse_args()

raw = sorted((a.data / a.well).glob("t*.tif"), key=lambda f: int(f.stem[1:]))   # t1000 comes after t999
imgs = np.stack([tifffile.imread(f) for f in raw])
masks = np.stack([tifffile.imread(a.masks / f"m{f.stem[1:]}.tif") for f in raw])
model = (Trackastra.from_folder(Path(a.model), device="cuda") if Path(a.model).is_dir()
         else Trackastra.from_pretrained(a.model, device="cuda"))
graph, _ = model.track(imgs, masks, mode=a.mode)
df, relabeled = graph_to_ctc(graph, masks)

gt = (a.out or a.data) / f"{a.sequence}_GT"
for d in (gt / "SEG", gt / "TRA"):
    d.mkdir(parents=True, exist_ok=True)
for t, f in enumerate(raw):
    m = np.asarray(relabeled[t]).astype(np.uint16)
    tifffile.imwrite(gt / "SEG" / f"man_seg{t:03d}.tif", m, compression="zlib")
    tifffile.imwrite(gt / "TRA" / f"man_track{t:03d}.tif", m, compression="zlib")
df.to_csv(gt / "TRA" / "man_track.txt", index=False, header=False, sep=" ")
L = df.t2 - df.t1 + 1
print(f"{len(raw)} frames, {len(df)} tracks ({(L <= 2).mean():.0%} of 1-2 frames, {(L == len(raw)).sum()} full) -> {gt}")
