"""Image features for scripts/screen/endpoint_detector.py, from a general pretrained cell encoder (Cellpose-SAM's ViT, not our
fine-tune): a crop around a mask, scaled so a cell is about 30 px across (the card's diameter d), goes through the
encoder; the feature map (32 x 32 x 256, stride 8) is averaged over the mask, giving one unit vector per mask. Per
endpoint (interior track end or start): here (its mask), other (the same place on the other side: next frame for an
end, previous for a start), partner (the likely other half of a break, scripts/screen/endpoint_detector.py partners_*.parquet),
neighbor (the nearest other mask); per well, typical (masks drawn at random), the reference of what a cell looks
like in this movie. Grayscale goes into the first of the three input channels, as Cellpose does.

Run with an environment that has cellpose>=4:
  CUDA_VISIBLE_DEVICES=0 python scripts/screen/endpoint_embed.py --card cards/complexeye/<well>.yaml --dir work/screen/endpoint_detector10
-> <dir>/embed_<well>.npz (arrays here, other, partner, neighbor in the order of endpoints_<well>.parquet; typical)
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, tifffile, yaml, torch
import torch.nn.functional as Fn
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[2]
SIZE, TOK, CELL_PX = 256, 32, 30.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--card", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--n-typical", type=int, default=400)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    c = yaml.safe_load(open(a.card)); seq = c["paths"]["sequence"]; data = ROOT / c["paths"]["data"]
    d = float(c["measured"]["diameter_px"]); s = CELL_PX / d; half = int(round(SIZE / 2 / s))
    seg_dir, raw_dir = data / f"{seq}_GT" / "SEG", data / c["paths"].get("images", seq)
    E = pd.read_parquet(a.dir / f"endpoints_{seq}.parquet")
    Pn = pd.read_parquet(a.dir / f"partners_{seq}.parquet")
    span = {}
    for line in (data / f"{seq}_GT" / "TRA" / "man_track.txt").read_text().split("\n"):
        if line.strip():
            i, b, e, _ = map(int, line.split()); span[i] = (b, e)
    n = len(list(seg_dir.glob("man_seg*.tif")))
    # items: (image frame, mask frame, mask id, slot, row)
    items = []
    for k, (tr, t, side, partner) in enumerate(zip(E.track, E.t, E.side, Pn.partner)):
        other = t + 1 if side == "end" else t - 1
        items += [(t, t, tr, "here", k), (other, t, tr, "other", k), (t, t, -1, "neighbor", k)]
        if partner >= 0 and partner in span:
            pf = span[partner][0] if side == "end" else span[partner][1]
            items.append((pf, pf, int(partner), "partner", k))
    rng = np.random.default_rng(0)
    for j, f in enumerate(rng.integers(0, n, a.n_typical)):
        items.append((int(f), int(f), -2, "typical", j))
    from cellpose import models
    net = models.CellposeModel(gpu=True, pretrained_model="cpsam").net.eval()
    dt = next(net.parameters()).dtype
    def encode(x):
        h = net.encoder.patch_embed(x)
        if net.encoder.pos_embed is not None: h = h + net.encoder.pos_embed
        for b in net.encoder.blocks: h = b(h)
        return net.encoder.neck(h.permute(0, 3, 1, 2))          # B x 256 x 32 x 32
    lab_c, img_c = {}, {}
    def lab(f):
        if f not in lab_c:
            if len(lab_c) > 8: lab_c.pop(next(iter(lab_c)))
            lab_c[f] = tifffile.imread(seg_dir / f"man_seg{f:03d}.tif")
        return lab_c[f]
    def img(f):
        if f not in img_c:
            if len(img_c) > 8: img_c.pop(next(iter(img_c)))
            x = tifffile.imread(raw_dir / f"t{f:03d}.tif").astype(np.float32)
            lo, hi = np.percentile(x, [1, 99]); img_c[f] = (x - lo) / (hi - lo + 1e-6)
        return img_c[f]
    def crop(x, cy, cx):
        y0, x0 = int(round(cy)) - half, int(round(cx)) - half
        return np.pad(x, half)[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]
    out = {"here": np.full((len(E), 256), np.nan, np.float32), "other": np.full((len(E), 256), np.nan, np.float32),
           "partner": np.full((len(E), 256), np.nan, np.float32), "neighbor": np.full((len(E), 256), np.nan, np.float32),
           "typical": np.full((a.n_typical, 256), np.nan, np.float32)}
    items.sort(key=lambda it: (it[1], it[0]))                      # read each frame once, more or less
    batch, meta = [], []
    def flush():
        if not batch: return
        x = torch.from_numpy(np.stack([b[0] for b in batch])).to("cuda", dt)
        w = torch.from_numpy(np.stack([b[1] for b in batch])).to("cuda", torch.float32)
        with torch.no_grad():
            z = encode(x).float()
        v = (z * w[:, None]).sum((2, 3)) / w.sum((1, 2))[:, None].clamp_min(1e-6)
        v = Fn.normalize(v, dim=1).cpu().numpy()
        for (slot, row), vec in zip(meta, v):
            out[slot][row] = vec
        batch.clear(); meta.clear()
    rng2 = np.random.default_rng(1)
    for f_img, f_mask, mid, slot, row in items:
        L = lab(f_mask)
        if mid == -1:                                               # nearest other mask to the endpoint
            tr = int(E.track.iloc[row]); y, x = E.y.iloc[row], E.x.iloc[row]
            ids = np.unique(L[max(0, int(y) - 3 * half):int(y) + 3 * half, max(0, int(x) - 3 * half):int(x) + 3 * half])
            ids = ids[(ids > 0) & (ids != tr)]
            if not len(ids): continue
            com = ndimage.center_of_mass(np.ones_like(L), L, ids)
            mid = int(ids[np.argmin([np.hypot(cy - y, cx - x) for cy, cx in com])])
        if mid == -2:                                               # a random mask of this frame
            ids = np.unique(L); ids = ids[ids > 0]
            if not len(ids): continue
            mid = int(rng2.choice(ids))
        m = L == mid
        if not m.any(): continue
        cy, cx = ndimage.center_of_mass(m)
        im, mk = crop(img(f_img), cy, cx), crop(m.astype(np.float32), cy, cx)
        im = Fn.interpolate(torch.from_numpy(im)[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()
        wk = Fn.adaptive_avg_pool2d(torch.from_numpy(mk)[None, None], TOK)[0, 0].numpy()
        x3 = np.zeros((3, SIZE, SIZE), np.float32); x3[0] = im
        batch.append((x3, wk)); meta.append((slot, row))
        if len(batch) == a.batch: flush()
    flush()
    np.savez_compressed(a.dir / f"embed_{seq}.npz", **out)
    print(seq, {k: int((~np.isnan(v).any(1)).sum()) for k, v in out.items()}, "vectors")


if __name__ == "__main__":
    main()
