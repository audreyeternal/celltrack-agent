"""Convert a napari-style ComplexEye zarr (raw_data, segmentation_data, tracking_data) to the CTC layout
the rest of the pipeline reads: <out>/<seq>/t###.tif and <out>/<seq>_GT/{SEG,TRA}/ with man_track.txt.

tracking_data rows are (track_id, t, y, x). Each point is attached to the segmentation label under it
(or the nearest label within --snap px); that mask is then written with the track's id. Tracks that skip
frames are split into contiguous pieces linked by a parent entry, as CTC does for gap closing.
Labels no track reaches get a fresh single-piece track, so every mask stays in the output.

  python zarr_to_ctc.py data/complexeye/04_G8.zarr data/complexeye 04_G8z [--check-only]
"""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, tifffile, zarr
from scipy import ndimage


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("zarr", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("sequence")
    p.add_argument("--snap", type=float, default=3.0)
    p.add_argument("--check-only", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    z = zarr.open_group(str(a.zarr), mode="r")
    raw, seg, tr = z["raw_data"], z["segmentation_data"], z["tracking_data"][:]
    T = raw.shape[0]
    by_t = defaultdict(list)
    for tid, t, y, x in tr:
        by_t[int(t)].append((int(tid), int(y), int(x)))

    stats = Counter()
    assign = {}  # (t, label) -> track id
    for t in range(T):
        s = seg[t]
        labels = np.unique(s); labels = labels[labels > 0]
        stats["labels"] += len(labels)
        coms = dict(zip(labels.tolist(), ndimage.center_of_mass(np.ones_like(s), s, labels))) if len(labels) else {}
        taken = defaultdict(list)
        for tid, y, x in by_t.get(t, []):
            stats["points"] += 1
            lab = int(s[min(max(y, 0), s.shape[0] - 1), min(max(x, 0), s.shape[1] - 1)])
            if lab == 0 and coms:
                ls = np.array(list(coms)); cs = np.array(list(coms.values()))
                d = np.hypot(cs[:, 0] - y, cs[:, 1] - x); k = int(np.argmin(d))
                if d[k] <= a.snap:
                    lab = int(ls[k]); stats["points_snapped"] += 1
            if lab == 0:
                stats["points_off_mask"] += 1
                continue
            taken[lab].append(tid)
        for lab, tids in taken.items():
            if len(tids) > 1:
                stats["labels_with_2+_tracks"] += 1
            assign[(t, lab)] = tids[0]
        stats["labels_without_track"] += sum(1 for l in labels.tolist() if l not in taken)
        if t % 100 == 0:
            print(f"  frame {t}/{T}")

    frames_of = defaultdict(list)
    for (t, lab), tid in assign.items():
        frames_of[tid].append(t)
    gaps = sum(1 for fs in frames_of.values() for i in range(1, len(sorted(fs))) if sorted(fs)[i] - sorted(fs)[i - 1] > 1)
    stats["tracks"] = len(frames_of); stats["track_gaps"] = gaps
    print(json.dumps(stats, indent=1))
    if a.check_only:
        return

    # contiguous pieces -> CTC ids (1-based), parents link pieces across gaps
    piece_of, lines, next_id = {}, [], 1
    for tid in sorted(frames_of):
        fs = sorted(set(frames_of[tid])); start = prev_piece = None
        for i, t in enumerate(fs):
            if start is None or t != fs[i - 1] + 1:
                if start is not None:
                    lines.append([cur, start, fs[i - 1], parent])
                    prev_piece = cur
                cur, start, parent = next_id, t, (prev_piece or 0)
                next_id += 1
            piece_of[(tid, t)] = cur
        lines.append([cur, start, fs[-1], parent])

    seq_dir, gt = a.out / a.sequence, a.out / f"{a.sequence}_GT"
    for d in (seq_dir, gt / "SEG", gt / "TRA"):
        d.mkdir(parents=True, exist_ok=True)
    extra = 0
    for t in range(T):
        s = seg[t]; out = np.zeros(s.shape, np.uint16)
        for lab in np.unique(s):
            if lab == 0:
                continue
            tid = assign.get((t, int(lab)))
            if tid is None:  # detection no track reached: keep it as its own one-frame track
                cid = next_id; next_id += 1; extra += 1
                lines.append([cid, t, t, 0])
            else:
                cid = piece_of[(tid, t)]
            out[s == lab] = cid
        tifffile.imwrite(seq_dir / f"t{t:03d}.tif", np.asarray(raw[t]).round().clip(0, 255).astype(np.uint8))
        tifffile.imwrite(gt / "SEG" / f"man_seg{t:03d}.tif", out, compression="zlib")
        tifffile.imwrite(gt / "TRA" / f"man_track{t:03d}.tif", out, compression="zlib")
    (gt / "TRA" / "man_track.txt").write_text("".join(f"{i} {b} {e} {p}\n" for i, b, e, p in sorted(lines)))
    print(f"wrote {T} frames, {len(lines)} CTC tracks ({extra} one-frame tracks for untracked labels) -> {a.out}")


if __name__ == "__main__":
    main()
