"""Segment many sequences with one Cellpose-SAM model loaded once (scripts/data/cpsam_segment.py does one sequence per
process). Every process takes the frames f of the listed sequences with (running index of f) % n == k, so n processes on
n GPUs share the work evenly whatever the sequences' sizes. Requires an environment with cellpose>=4.

  CUDA_VISIBLE_DEVICES=<g> python scripts/data/segment_many.py <list> --model <path> --shard k/n [--cellprob 0]
<list>: one '<frames dir> <out dir>' per line. Writes <out dir>/m###.tif (uint16 labels); frames done are skipped.
"""
import argparse
from pathlib import Path
import numpy as np, tifffile
from cellpose import models

p = argparse.ArgumentParser()
p.add_argument("list", type=Path)
p.add_argument("--model", required=True)
p.add_argument("--shard", default="0/1")
p.add_argument("--cellprob", type=float, default=0.0)
p.add_argument("--batch", type=int, default=64)
a = p.parse_args()
k, n = map(int, a.shard.split("/"))
jobs = []
for line in open(a.list):
    if line.strip():
        fr, out = map(Path, line.split())
        out.mkdir(parents=True, exist_ok=True)
        jobs += [(f, out / f"m{f.stem[1:]}.tif") for f in sorted(fr.glob("t*.tif"), key=lambda f: int(f.stem[1:]))]
mine = [j for i, j in enumerate(jobs) if i % n == k and not j[1].exists()]
model = models.CellposeModel(gpu=True, pretrained_model=a.model)
for i, (f, o) in enumerate(mine):
    labels = model.eval(tifffile.imread(f), batch_size=a.batch, cellprob_threshold=a.cellprob)[0]
    tifffile.imwrite(o, labels.astype(np.uint16), compression="zlib")
    if i % 200 == 0:
        print(f"shard {a.shard}: {i + 1} / {len(mine)}", flush=True)
print(f"shard {a.shard}: done, {len(mine)} frames", flush=True)
