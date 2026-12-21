"""Every interior track end and start of a tracking as an alarm queue for harness.events, unclassified: what the
endpoint screen (scripts/screen/endpoint_detector.py) starts from, before its classifier says which are errors. A
division leaves three of them (the mother's end, two daughters' starts), so this queue reaches every division the
tracker made, and every one it missed that left a track start or end behind.

  python scripts/ctc/endpoints.py --card cards/ctc/<seq>c.yaml      -> <workspace>/anchors_endpoints.json

Interior as in scripts/screen/break_detector.py: not in the first (start) or last (end) frame, the mask's centre more
than one cell diameter from the image edge. --padding-edge (off by default): pixels that are exactly 0 in the frame
(a mosaic's padding or the margin of drift-aligned frames) count as edge too, so the
centre must also be more than one diameter from them. A start the tracker made a daughter names its mother as partner
("likely the same cell as track": harness.events puts both in one event), so a tracker division is one event.
"""
import argparse, json, sys
from pathlib import Path
import tifffile
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import config as cfg  # noqa: E402
from harness.eval.taxonomy import _objects  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--card", type=Path, required=True)
p.add_argument("--out", default="anchors_endpoints.json")
p.add_argument("--padding-edge", action="store_true", help="zero pixels of the frame count as image edge (see the header)")
a = p.parse_args()
cfg.use(a.card, ROOT / "policies/default.yaml")
card = cfg.card()
seg = card.gt() / "SEG"
tr = {i: (b, e, q) for i, b, e, q in (map(int, l.split()) for l in (card.gt() / "TRA/man_track.txt").read_text().split("\n") if l.strip())}
n, d = card.n_frames, card.diameter
need = {}
for i, (b, e, _) in tr.items():
    need.setdefault(b, set()).add(i); need.setdefault(e, set()).add(i)
H, W = tifffile.imread(seg / "man_seg000.tif").shape
out = []
padded = 0
for f, ids in sorted(need.items()):
    obj = _objects(tifffile.imread(seg / f"man_seg{f:03d}.tif"))
    if a.padding_edge:
        from scipy.ndimage import distance_transform_edt
        inside = distance_transform_edt(tifffile.imread(card.images_dir / f"t{f:03d}.tif") != 0)   # px to the nearest 0
    for i in sorted(ids):
        if i not in obj:
            continue
        y, x, _ = obj[i]
        if min(y, x, H - y, W - x) <= d:
            continue
        if a.padding_edge and inside[min(int(round(y)), H - 1), min(int(round(x)), W - 1)] <= d:
            padded += (tr[i][1] == f and f < n - 1) + (tr[i][0] == f and f > 0)
            continue
        b, e, q = tr[i]
        if e == f and f < n - 1:
            out.append({"t": f, "id": i, "yx": [float(y), float(x)], "reasons": ["end"], "score": 1.0, "evidence": {"track": i, "end": f}})
        if b == f and f > 0:
            ev = {"track": i, "start": f}
            if q:
                ev["likely the same cell as track"] = q
            out.append({"t": f, "id": i, "yx": [float(y), float(x)], "reasons": ["start"], "score": 1.0, "evidence": ev})
card.workspace.mkdir(parents=True, exist_ok=True)
(card.workspace / a.out).write_text(json.dumps(out))
print(f"{card.sequence}: {len(out)} endpoints ({sum(1 for x in out if 'end' in x['evidence'])} ends, "
      f"{sum(1 for x in out if 'start' in x['evidence'])} starts, {sum(1 for x in out if 'likely the same cell as track' in x['evidence'])} of them tracker daughters) -> {card.workspace / a.out}"
      + (f"; {padded} left out next to padding" if a.padding_edge else ""))
