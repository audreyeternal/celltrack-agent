"""Window panels (L0): a frame of the sequence cropped to the window and upscaled, the tracker's outlines and the
tracks' letters drawn on it, a header band. Geometry and drawing are the benchmark renderer's (celltrack-bench,
imported from a patched copy until 2026-11-04): 768 px panels, a 1 px colour contour over a 3 px black halo so the
cell interior stays visible, letters placed outside the cell where they cover neither a cell nor another letter.
Stored runs keep their images."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np, tifffile

PANEL_SIZE = 768
HEADER_PX = 58
SOURCE_COLOUR = (0, 190, 255)  # amber, BGR
FONT = cv2.FONT_HERSHEY_DUPLEX
LABEL_SCALE = 0.62
LABEL_HALO = 4
LABEL_CORE = 2
MAX_ZOOM = 4.0  # cells are ~30 px across: past ~4x every added pixel is interpolation


@dataclass
class Panel:
    """One rendered frame panel plus the label mask aligned to it."""
    image: np.ndarray  # (PANEL, PANEL, 3) uint8, BGR, no annotation
    mask: np.ndarray   # (PANEL, PANEL) int32 label ids
    display: dict      # label id -> letter

    def bbox(self, label):
        ys, xs = np.nonzero(self.mask == label)
        if not ys.size:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


@lru_cache(maxsize=512)
def _frame_path_map(directory, prefix):
    """frame number -> file, by globbing rather than assuming a zero-pad width."""
    out = {}
    for path in Path(directory).glob(f"{prefix}*.tif"):
        digits = path.stem[len(prefix):]
        if digits.isdigit():
            out[int(digits)] = str(path)
    return out


def resolve_frame(directory, prefix, frame):
    mapping = _frame_path_map(str(directory), prefix)
    if frame not in mapping:
        raise FileNotFoundError(f"frame {frame} not found as {directory}/{prefix}*.tif ({len(mapping)} frames present, "
                                f"range {min(mapping) if mapping else '-'}..{max(mapping) if mapping else '-'})")
    return mapping[frame]


@lru_cache(maxsize=64)
def _read_2d(path):
    array = tifffile.imread(path)
    while array.ndim > 2:
        array = array[0]
    return array


def _stretch(array, lo_pct=0.5, hi_pct=99.5):
    values = array.astype(np.float32)
    lo, hi = np.percentile(values, (lo_pct, hi_pct))
    scaled = np.clip((values - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)


def load_frame(meta, frame):
    """Unannotated image and label mask of a frame, cropped to the window. meta is harness.prompt.meta_of's: the
    CTC layout under meta["_harness_source_data_root"] (harness.data.render_root), the window's crop_yxyx."""
    root = Path(meta["_harness_source_data_root"])
    dataset, sequence = str(meta["dataset"]), str(meta["sequence"])
    y0, x0, y1, x1 = (int(v) for v in meta["crop_yxyx"])
    raw = _read_2d(resolve_frame(root / "datasets" / dataset / sequence, "t", frame))
    image = cv2.resize(_stretch(raw[y0:y1, x0:x1]), (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_CUBIC)
    labels = _read_2d(resolve_frame(root / "datasets" / dataset / f"{sequence}_GT" / "TRA", "man_track", frame))
    mask = cv2.resize(labels[y0:y1, x0:x1].astype(np.int32), (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), mask


def _text(canvas, text, org):
    cv2.putText(canvas, text, org, FONT, LABEL_SCALE, (255, 255, 255), LABEL_HALO, cv2.LINE_AA)
    cv2.putText(canvas, text, org, FONT, LABEL_SCALE, (0, 0, 0), LABEL_CORE, cv2.LINE_AA)


def draw_outlines(panel, colour):
    canvas = panel.image.copy()
    for label in panel.display:
        contours, _ = cv2.findContours((panel.mask == label).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.drawContours(canvas, contours, -1, colour, 1, cv2.LINE_AA)
    return canvas


def draw_labels(canvas, panel):
    """Place every letter outside its cell, avoiding cell bodies and other letters."""
    occupied = (panel.mask > 0).astype(np.uint8)
    placed = []
    for label, name in sorted(panel.display.items(), key=lambda kv: kv[1]):
        bb = panel.bbox(label)
        if bb is None:
            continue
        bx0, by0, bx1, by1 = bb
        (tw, th), _ = cv2.getTextSize(name, FONT, LABEL_SCALE, LABEL_CORE)
        chosen = None
        candidates = (
            (bx1 + 6, by0 - 6), (bx1 + 6, by0 + th + 6), (bx0 - tw - 6, by0 - 6), (bx0 - tw - 6, by0 + th + 6),
            (bx0, by0 - 10), (bx0, by1 + th + 10), (bx1 + 6, (by0 + by1 + th) // 2), (bx0 - tw - 6, (by0 + by1 + th) // 2),
        )
        for ox, oy in candidates:
            if ox < 2 or oy - th < 2 or ox + tw > PANEL_SIZE - 2 or oy > PANEL_SIZE - 2:
                continue
            box = (ox - 2, oy - th - 2, ox + tw + 2, oy + 2)
            if occupied[max(0, box[1]) : box[3], max(0, box[0]) : box[2]].any():
                continue
            if any(not (box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3]) for p in placed):
                continue
            chosen = (ox, oy, box)
            break
        if chosen is None:  # last resort: nudge inside the frame and accept an overlap
            ox = min(bx1 + 6, PANEL_SIZE - tw - 4)
            oy = max(by0 - 6, th + 4)
            chosen = (ox, oy, (ox - 2, oy - th - 2, ox + tw + 2, oy + 2))
        _text(canvas, name, (chosen[0], chosen[1]))
        placed.append(chosen[2])


def header(width, text):
    band = np.full((HEADER_PX, width, 3), 18, np.uint8)
    cv2.putText(band, text, (12, 38), FONT, 0.78, (255, 255, 255), 1, cv2.LINE_AA)
    return band


def crop_region(panel, bbox_norm, zoom, out_cap=768):
    """A normalized box of the panel upscaled by `zoom` (at most MAX_ZOOM), the longer side capped at out_cap px."""
    x0, y0, x1, y1 = (float(v) for v in bbox_norm)
    x0, y0 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, y0))
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"empty bbox {bbox_norm}")
    px0, py0 = int(x0 * PANEL_SIZE), int(y0 * PANEL_SIZE)
    px1, py1 = max(px0 + 1, int(x1 * PANEL_SIZE)), max(py0 + 1, int(y1 * PANEL_SIZE))
    patch = panel.image[py0:py1, px0:px1]
    zoom = max(1.0, min(MAX_ZOOM, float(zoom)))
    target = min(out_cap, int(max(patch.shape[:2]) * zoom))
    scale = target / max(patch.shape[:2])
    return cv2.resize(patch, (max(1, int(patch.shape[1] * scale)), max(1, int(patch.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
