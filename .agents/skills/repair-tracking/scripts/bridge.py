"""Make one connected mask out of disconnected parts of a cell along the visible bridge in the image.
bridge(im, lab, i) -> bool mask of label i with its parts joined, or None where another cell lies in between.
Used by repair_cli.py after merge_detections and join_parts."""
import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric

EIGHT = np.ones((3, 3), int)


def bridge(im, lab, i, pad=12):
    ys, xs = np.nonzero(lab == i)
    sl = np.s_[max(ys.min() - pad, 0):ys.max() + pad + 1, max(xs.min() - pad, 0):xs.max() + pad + 1]
    m, other = lab[sl] == i, (lab[sl] != i) & (lab[sl] > 0)
    g = im[sl].astype(float)
    ground = np.median(g[lab[sl] == 0]) if (lab[sl] == 0).any() else np.median(g)
    side = 1 if np.median(g[m]) >= ground else -1       # cell brighter or darker than background
    dev = ndimage.gaussian_filter(side * (g - ground), 0.7)
    ref = max(np.percentile(dev[m], 75), 1e-6)
    cost = 1.05 - np.clip(dev / ref, 0, 1)
    cost[other] = -1                                    # blocked by neighboring cells
    while True:
        l, n = ndimage.label(m, EIGHT)
        if n < 2:
            break
        cost[m] = 1e-3
        big = 1 + int(np.argmax(np.bincount(l.ravel())[1:]))
        mcp = MCP_Geometric(cost)
        acc, _ = mcp.find_costs(np.argwhere(l == big))
        rest = np.argwhere((l > 0) & (l != big))
        end = rest[np.argmin(acc[tuple(rest.T)])]
        if not np.isfinite(acc[tuple(end)]):
            return None
        line = np.zeros_like(m)
        line[tuple(np.array(mcp.traceback(end)).T)] = True
        m |= line | (ndimage.binary_dilation(line, EIGHT) & ~other)
    out = np.zeros(lab.shape, bool)
    out[sl] = m
    return out
