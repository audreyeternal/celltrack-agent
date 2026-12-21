"""Bar charts for slides (2026-11-18): general tracking metrics of the original Trackastra (general_2d), Trackastra
fine-tuned on the full model's training set (split by dividing/non-dividing), and the agent (models/agent_allsets_v1_e2, round 2,
--reseg). Numbers from work/allsets_v1/ctc_metrics*.tsv (py-ctcmetrics):
  complexeye  the three ComplexEye test wells (01_A1c/01_A2c/01_A3c), mean over the wells
  overall     the whole test set (56 sequences: the five unseen collections, DeepSea 9, DNN 34, the ComplexEye wells),
              mean per test set, then over the four sets (each weighted equally); BC(2) over the sets with divisions

  python scripts/eval/plot_ce_metrics_bar.py [--set complexeye|overall] [--out output/figures/<set>_metrics]
      -> <out>.png, <out>.svg
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

SETS = {  # metrics (name, second line), values per method (original, fine-tuned, agent), footnote
    "complexeye": ([("HOTA", ""), ("IDF1", ""), ("CT", "complete tracks")],
                   [[0.873, 0.837, 0.289], [0.897, 0.868, 0.313], [0.954, 0.952, 0.466]],
                   "ComplexEye test wells (n = 3) · higher is better"),
    "overall": ([("HOTA", ""), ("IDF1", ""), ("CT", "complete tracks"), ("BC(2)", "division accuracy")],
                [[0.878, 0.856, 0.426, 0.562], [0.890, 0.872, 0.445, 0.620], [0.926, 0.922, 0.559, 0.752]],
                "Whole test set: 5 unseen collections, DeepSea, DNN, ComplexEye (56 sequences), "
                "each set weighted equally · higher is better"),
}
STYLE = [("Trackastra (original)", "#cfcec7", "#52514e"), ("Trackastra (fine-tuned)", "#8f8d86", "#52514e"),
         ("Agent", "#2a78d6", "#0b0b0b")]   # name, fill, value-label ink
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

p = argparse.ArgumentParser()
p.add_argument("--set", default="complexeye", choices=SETS)
p.add_argument("--out", type=Path)
a = p.parse_args()
a.out = a.out or Path(f"output/figures/{a.set}_metrics")
METRICS, vals, NOTE = SETS[a.set]
METHODS = [(n, v, f, k) for (n, f, k), v in zip(STYLE, vals)]
a.out.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)

ax.set_xlim(-0.6, len(METRICS) - 0.4); ax.set_ylim(0, 1.05)
ax.set_xticks(range(len(METRICS)))
ax.set_xticklabels([f"{n}\n{d}" if d else n for n, d in METRICS], fontsize=11, color=INK)
for t, (n, d) in zip(ax.get_xticklabels(), METRICS):
    t.set_linespacing(1.3)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", ".25", ".50", ".75", "1"], fontsize=9, color=MUTED)
ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS); ax.spines["bottom"].set_linewidth(0.8)
ax.tick_params(axis="both", length=0, pad=6)

handles = [Rectangle((0, 0), 1, 1, fc=f, ec="none") for _, _, f, _ in METHODS]
ax.legend(handles, [n for n, *_ in METHODS], loc="upper left", bbox_to_anchor=(0, 1.13), ncol=3, frameon=False,
          fontsize=10, labelcolor=INK2, handlelength=1.0, handleheight=1.0, columnspacing=1.6)
fig.text(0.99, 0.015, NOTE, ha="right", va="bottom", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
# the bars, after the layout so that their round data ends can be drawn round on screen: one outline each, square at
# the baseline, a quarter ellipse (round in pixels) at each top corner
fig.canvas.draw()
(px0, py0), (px1, py1) = ax.transData.transform([(0, 0), (1, 1)])
asp = (px1 - px0) / (py1 - py0)          # y units per x unit, on screen
bw, gap, r = 0.22, 0.025, 0.03           # bar width, surface gap between neighbouring bars, corner radius (x units)
arc = np.linspace(0, np.pi / 2, 12)
for m, (name, vals, fill, ink) in enumerate(METHODS):
    for i, v in zip(range(len(METRICS)), vals):
        x0 = i + (m - 1) * (bw + gap) - bw / 2; x1 = x0 + bw; ry = r * asp
        right = [(x1 - r + r * np.cos(t), v - ry + ry * np.sin(t)) for t in arc]
        left = [(x0 + r - r * np.cos(t), v - ry + ry * np.sin(t)) for t in arc[::-1]]
        ax.add_patch(Polygon([(x0, 0), (x1, 0), *right, *left], closed=True, fc=fill, ec="none", zorder=3))
        ax.text(x0 + bw / 2, v + 0.015, f"{v:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=9.5,
                color=ink, fontweight="bold" if name == "Agent" else "normal", zorder=4)
for ext in ("png", "svg"):
    fig.savefig(a.out.with_suffix(f".{ext}"), facecolor=SURFACE)
print(a.out.with_suffix(".png"), a.out.with_suffix(".svg"))
