"""Masks and tracks of a sequence in CTC layout (L0): crops, per-frame cell statistics, track ranges."""
import json, os, shutil, threading
import numpy as np, tifffile
from scipy import ndimage

from . import config as cfg



class Seg:
    def __init__(self, data, seq, crop):
        self.data, self.seq, self.crop, self.cache = data, seq, crop, {}

    def __call__(self, t):
        if t not in self.cache:
            y0, x0, y1, x1 = self.crop
            self.cache[t] = tifffile.imread(self.data / f"{self.seq}_GT" / "SEG" / f"man_seg{t:03d}.tif")[y0:y1, x0:x1]
        return self.cache[t]

    def stats(self, t, label):
        m = self(t) == label
        if not m.any():
            return None
        cy, cx = ndimage.center_of_mass(m)
        side = m.shape[0]
        return int(m.sum()), (cx / side, cy / side)


class FnSeg(Seg):
    """Seg over labels given by a function (corrected labels), with the same stats()."""
    def __init__(self, fn):
        self.fn, self.cache = fn, {}

    def __call__(self, t):
        if t not in self.cache:
            self.cache[t] = self.fn(t)
        return self.cache[t]


def stats(seg):
    """{label: (centroid (y, x), area)}. Sums over the foreground pixels by label index rather than
    ndimage.center_of_mass, whose cost grows with the largest label value (composed labels reach 10^7)."""
    yy, xx = np.nonzero(seg)
    if not len(yy):
        return {}
    ids, inv = np.unique(seg[yy, xx], return_inverse=True)
    area = np.bincount(inv)
    cy, cx = np.bincount(inv, weights=yy) / area, np.bincount(inv, weights=xx) / area
    return {int(i): (np.array([y, x]), int(a)) for i, y, x, a in zip(ids, cy, cx, area)}


def overlaps(a, b):
    m = (a > 0) & (b > 0)
    pairs, n = np.unique(np.stack([a[m], b[m]]).astype(np.int64), axis=1, return_counts=True)
    return {(int(x), int(y)): int(c) for (x, y), c in zip(pairs.T, n)}


def frame_stats(data, seq, n_frames, cache):
    if cache.exists():
        return {int(t): {int(i): v for i, v in d.items()} for t, d in json.loads(cache.read_text()).items()}
    out = {}
    for f in range(n_frames):
        s = stats(tifffile.imread(data / f"{seq}_GT" / "SEG" / f"man_seg{f:03d}.tif"))
        out[f] = {i: [float(c[0]), float(c[1]), a] for i, (c, a) in s.items()}
    cache.write_text(json.dumps(out))
    return out


_fs, _fs_lock = {}, threading.Lock()


def tracker_area(f, t):
    """Full-frame area of tracker mask t in frame f (the card's sequence), None if there is none."""
    card = cfg.card()
    key = (str(card.data_dir), card.sequence)
    if key not in _fs:
        with _fs_lock:
            if key not in _fs:
                _fs[key] = frame_stats(card.data_dir, card.sequence, card.n_frames, card.workspace / "frame_stats_cache.json")
    v = _fs[key].get(f, {}).get(t)
    return v[2] if v else None


def cut_by_crop(f, t, crop_area):
    """True when less than half of tracker mask t lies in the window's crop: from the crop alone it cannot be told
    whether it is a cell (most of it, and the cell it belongs to, are outside), so no window may call it spurious."""
    full = tracker_area(f, int(t))
    return full is not None and crop_area < 0.5 * full


def track_ranges():
    out = {}
    for line in (cfg.card().gt() / "TRA" / "man_track.txt").read_text().splitlines():
        if line.strip():
            i, b, e, _ = map(int, line.split())
            out[i] = (b, e)
    return out


def track_parents():
    """{track: parent track} of the tracking under review (man_track.txt; no entry without a parent)."""
    out = {}
    for line in (cfg.card().gt() / "TRA" / "man_track.txt").read_text().splitlines():
        if line.strip():
            i, _, _, p = map(int, line.split())
            if p:
                out[i] = p
    return out


def seg_of(crop):
    """The tracking under review (the card's sequence), cropped."""
    return Seg(cfg.card().data_dir, cfg.card().sequence, crop)


def render_root(card=None):
    """The CTC layout the renderer reads (<root>/datasets/<dataset>/<seq> and <seq>_GT/TRA), with TRA pointing
    at the full SEG masks; made from the card's data on first use."""
    card = card or cfg.card()
    root = card.render_root
    ds = root / "datasets" / card.dataset
    img, tra = ds / card.sequence, ds / f"{card.sequence}_GT" / "TRA"
    with _render_lock:  # event windows are built in parallel threads
        # another process (a second model's run on the same well) may make them at the same time: whoever comes
        # second keeps the first one's
        if not img.exists():
            ds.mkdir(parents=True, exist_ok=True)
            try:
                img.symlink_to(card.images_dir.resolve())
            except FileExistsError:
                pass
        if not tra.exists():  # filled under a temporary name, so a reader never sees half of it
            tmp = tra.with_name(f"TRA.tmp{os.getpid()}")
            tmp.mkdir(parents=True)
            for f in sorted((card.gt() / "SEG").glob("man_seg*.tif")):
                (tmp / f.name.replace("man_seg", "man_track")).symlink_to(f.resolve())
            try:
                tmp.rename(tra)
            except OSError:  # FileExistsError, or ENOTEMPTY when the other one's directory is already there
                shutil.rmtree(tmp)
    return root


_render_lock = threading.Lock()
