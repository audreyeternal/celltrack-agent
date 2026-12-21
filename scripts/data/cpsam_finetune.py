"""Fine-tune Cellpose-SAM on annotated masks so the initial tracker segmentation matches the target modality.
Train only on training sequences (never held-out test movies). Requires an environment with cellpose>=4.

  python scripts/data/cpsam_finetune.py --wells 02_F2 04_G8 08_C4 --out models/cpsam_ce [--every 10 --epochs 100]

Continued training: --init starts from an existing fine-tuned checkpoint instead of Cellpose-SAM off the shelf, and
--pairs adds extra sequences listed one per line as '<frames dir> <masks dir> [every] [border_px]' in a text file:

  python scripts/data/cpsam_finetune.py --init models/cpsam_ce/models/cpsam_ce --wells 02_F2 04_G8 08_C4 \
      --pairs <pairs.txt> --out models/cpsam_custom --name cpsam_custom

A --pairs line may carry a fourth number, a border in pixels cut off frame and labels on every side (for example,
the Cell Tracking Challenge field of interest). Mask files may be m###.tif or man_seg###.tif (CTC layout).
"""
import argparse
from pathlib import Path
import numpy as np, tifffile
from cellpose import models, train

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, default=Path("data/complexeye"))
p.add_argument("--wells", nargs="*", default=[], help="raw <well>/t###.tif with hand-corrected <well>_GT/SEG")
p.add_argument("--pairs", type=Path, help="text file: '<frames dir> <masks dir> [every] [border px]' per line (t###.tif; m###.tif or man_seg###.tif)")
p.add_argument("--init", help="model to start from (default: Cellpose-SAM off the shelf)")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--name", default="cpsam_complexeye", help="model file name under <out>/models/")
p.add_argument("--every", type=int, default=10, help="take every n-th frame (neighbouring frames are near copies)")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--min-masks", type=int, default=5, help="training images with fewer masks are dropped (Cellpose default 5; "
               "1 keeps small crops with few cells)")
a = p.parse_args()

imgs, labs, test_imgs, test_labs = [], [], [], []
def add(frames, label_of, every, border=0):
    cut = (slice(border, -border),) * 2 if border else (slice(None),) * 2
    for k, f in enumerate(sorted(frames.glob("t*.tif"), key=lambda f: int(f.stem[1:]))[::every]):
        y = label_of(f)
        if y is None:
            continue
        (test_imgs if k % 10 == 5 else imgs).append(tifffile.imread(f)[cut])
        (test_labs if k % 10 == 5 else labs).append(y.astype(np.int32)[cut])
for w in a.wells:
    add(a.data / w, lambda f: tifffile.imread(a.data / f"{w}_GT" / "SEG" / f"man_seg{f.stem[1:]}.tif"), a.every)
n_wells = len(imgs) + len(test_imgs)
if a.pairs:
    for line in open(a.pairs):
        if not line.strip() or line.startswith("#"):
            continue
        fr, ms, *ev = line.split()
        def label_of(f, ms=Path(ms)):
            m = next((m for m in (ms / f"m{f.stem[1:]}.tif", ms / f"man_seg{f.stem[1:]}.tif") if m.exists()), None)
            return tifffile.imread(m) if m else None
        add(Path(fr), label_of, int(ev[0]) if ev else a.every, int(ev[1]) if len(ev) > 1 else 0)
print(f"{len(imgs)} training frames, {len(test_imgs)} held-out frames ({n_wells} from wells {a.wells}, "
      f"{len(imgs) + len(test_imgs) - n_wells} from {a.pairs})")
a.out.mkdir(parents=True, exist_ok=True)
model = models.CellposeModel(gpu=True, pretrained_model=a.init) if a.init else models.CellposeModel(gpu=True)
path, losses, test_losses = train.train_seg(model.net, train_data=imgs, train_labels=labs, test_data=test_imgs,
                                            test_labels=test_labs, batch_size=a.batch, n_epochs=a.epochs,
                                            learning_rate=a.lr, weight_decay=0.1, save_path=a.out, min_train_masks=a.min_masks,
                                            model_name=a.name)
print(f"final train loss {losses[-1]:.4f}, test loss {test_losses[-1]:.4f} -> {path}")
