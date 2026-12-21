"""Bring a new movie into the layout the harness reads: <out>/t000.tif, t001.tif, ... (one 2-D image per frame).

  python scripts/data/import_frames.py <movie> <out>

<movie> is a folder of 2-D TIFFs (one per frame; ordered by the numbers in their names, then by name) or one multi-page
TIFF stack (T, H, W). Colour frames (H, W, 3|4) become grey (channel mean). The pixel type is kept (the renderer and
Cellpose-SAM scale intensities themselves). At most 1000 frames (the harness names frames t###).
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, tifffile


def natural(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]


def grey(a):
    return a[..., :3].mean(-1).astype(a.dtype) if a.ndim == 3 and a.shape[-1] in (3, 4) else a


p = argparse.ArgumentParser()
p.add_argument("movie", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()

if a.movie.is_dir():
    files = sorted([f for f in a.movie.iterdir() if f.suffix.lower() in (".tif", ".tiff")], key=natural)
    if not files:
        sys.exit(f"no .tif/.tiff files in {a.movie}")
    frames = (grey(tifffile.imread(f)) for f in files)
    n = len(files)
else:
    stack = tifffile.imread(a.movie)
    if stack.ndim == 4 and stack.shape[-1] in (3, 4):
        stack = grey(stack)
    if stack.ndim != 3:
        sys.exit(f"{a.movie}: expected a (T, H, W) stack, got shape {stack.shape}")
    frames, n = iter(stack), len(stack)
if n > 1000:
    sys.exit(f"{n} frames: the harness handles at most 1000 (frame names t###)")
a.out.mkdir(parents=True, exist_ok=True)
shape = None
for t, img in enumerate(frames):
    if img.ndim != 2:
        sys.exit(f"frame {t}: expected a 2-D image, got shape {img.shape}")
    if shape is None:
        shape = img.shape
    elif img.shape != shape:
        sys.exit(f"frame {t}: shape {img.shape} differs from frame 0 {shape}")
    tifffile.imwrite(a.out / f"t{t:03d}.tif", img)
print(f"{n} frames of {shape[0]} x {shape[1]} ({img.dtype}) -> {a.out}")
