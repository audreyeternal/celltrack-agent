"""Segment a sequence's frames with Cellpose-SAM: the detections of a tracker output for a well that has only a
hand annotation (scripts/data/trackastra_ctc.py links them). Run with an environment that has cellpose>=4;
one process per GPU, each taking every n-th frame.

  for g in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$g python scripts/data/cpsam_segment.py data/complexeye/17_C8 \
      data/complexeye/17_C8c_cpsam --shard $g/8 & done; wait
Writes <out>/m###.tif (uint16 labels). Defaults are the fine-tuned model (scripts/data/cpsam_finetune.py) at cellprob -1,
which every c-well card was made with; --model cpsam --cellprob 0 is Cellpose-SAM off the shelf.
--gamma g (default 1: the frame as it is) first normalises a frame as ultrack.imgproc.normalize does (quantiles 0.001
and 0.9999 to 0 and 1, clipped) and raises it to the power g: segmentation proposals of one model for ultrack.
"""
import argparse
from pathlib import Path
import numpy as np, tifffile
from cellpose import models

p = argparse.ArgumentParser()
p.add_argument("frames", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--shard", default="0/1", help="k/n: frames t with t %% n == k")
p.add_argument("--batch", type=int, default=64, help="Cellpose tiles per GPU batch")
FINETUNED = Path(__file__).resolve().parents[2] / "models/cpsam_ce/models/cpsam_ce"
p.add_argument("--model", default=str(FINETUNED), help="Cellpose model name or path (default: the fine-tune)")
p.add_argument("--cellprob", type=float, default=-1.0, help="cell probability threshold (0 for the off-the-shelf model)")
p.add_argument("--gamma", type=float, default=1.0, help="gamma correction of the normalised frame (1: none)")
a = p.parse_args()
k, n = map(int, a.shard.split("/"))
a.out.mkdir(parents=True, exist_ok=True)
if a.model != "cpsam" and not Path(a.model).exists():
    raise SystemExit(f"no model at {a.model} (scripts/data/cpsam_finetune.py makes it)")
model = models.CellposeModel(gpu=True, pretrained_model=a.model)
frames = sorted(a.frames.glob("t*.tif"))
for f in frames[k::n]:
    o = a.out / f"m{f.stem[1:]}.tif"
    if o.exists():
        continue
    img = tifffile.imread(f)
    if a.gamma != 1.0:
        img = img.astype(np.float32); img = img - np.quantile(img, 0.001); img = np.clip(img / np.quantile(img, 0.9999), 0, 1) ** a.gamma
    labels = model.eval(img, batch_size=a.batch, cellprob_threshold=a.cellprob)[0]
    tmp = o.with_name("." + o.name)                 # a run killed while it writes leaves no half mask that the next run skips
    tifffile.imwrite(tmp, labels.astype(np.uint16), compression="zlib")
    tmp.replace(o)
print(f"shard {a.shard}: {len(frames[k::n])} frames -> {a.out}")
