"""Evaluate the training-free interior-endpoint error screener across all held-out test movies of all 7 benchmark collections.

For every test movie, compares the grouped repair events (events.json) built from interior track starts and ends
(more than one cell diameter from the image border, excluding frame 0 starts and final-frame ends) against all
ground-truth whole-movie error events from the benchmark taxonomy (harness.eval.taxonomy / harness.agentic.score).

Reports per collection (5 in-distribution + 2 zero-shot OOD) and per error category (all 8 categories):
  - Full-field and interior-domain (>1 cell diameter from image edge) error counts
  - Target Recall: fraction of ground-truth errors assigned as a target of >=1 flagged repair case
    (focus tracks overlap the error's involved tracks, including swallowed tracks for merges, within crop & frames)
  - Window Recall: fraction of ground-truth errors falling inside >=1 flagged repair case's crop & frames
  - Event Precision (target / window): fraction of flagged events containing >=1 true tracking error
  - True-Division Events: fraction of non-error flagged events corresponding to a real reference cell division
  - Residual False-Alarm Rate: flagged events with neither a true tracking error nor a reference division
  - Screening Compression: flagged events per 1,000 cell-frames

Usage:
  python experiments/agentic/screener_eval.py [--json work/agentic/v6/screener_eval.json] [--md work/agentic/v6/screener_eval.md]
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.agentic import score as S
from harness.eval import taxonomy as T
from scripts.run.agentic_cases import merge_swallowed
from scripts.run.agentic_probe import base_of, card_of, errors_of

KINDS = ["merge", "split", "miss", "artifact", "break", "wrong link", "missed division", "false division"]
COL_ORDER = ["ComplexEye", "CTC 02", "DeepSea", "DNN", "TOIAM", "B. subtilis", "EpiCure"]
ID_COLS = {"ComplexEye", "CTC 02", "DeepSea", "DNN", "TOIAM"}
OOD_COLS = {"B. subtilis", "EpiCure"}


def gather_test_movies():
    split_rows = list(csv.DictReader(open(ROOT / "experiments/agentic/collection_config/split.tsv"), delimiter="\t"))
    return {
        "ComplexEye": [(w, ROOT / f"work/runs/{w}_events_alarm10w25") for w in ["01_A1c", "01_A2c", "01_A3c"]],
        "CTC 02": [(w, ROOT / f"work/runs/{w}_events_endpoints") for w in sorted(p.stem for p in (ROOT / "cards/ctc").glob("*02c.yaml"))],
        "DeepSea": [(r["tracking"], ROOT / f"work/allsets_v1/runs/{r['tracking']}_events") for r in split_rows if r["collection"] == "deepsea" and r["role"].startswith("test")],
        "DNN": [(r["tracking"], ROOT / f"work/allsets_v1/runs/{r['tracking']}_events") for r in split_rows if r["collection"] == "dnn" and r["role"].startswith("test")],
        "TOIAM": [(w, ROOT / f"work/agentic/runs/{w}_events") for w in ["03tf", "04tf"]],
        "B. subtilis": [(w, ROOT / f"work/ood_bsub/runs/{w}_events") for w in sorted(p.stem for p in (ROOT / "cards/ood_bsub").glob("*.yaml"))],
        "EpiCure": [(w, ROOT / f"work/ood_epicure/runs/{w}_events") for w in sorted(p.stem for p in (ROOT / "cards/ood_epicure").glob("*.yaml"))],
    }


def evaluate_movie(well: str, ev_dir: Path):
    card = card_of(well)
    d = float(card.diameter)
    H, W = tifffile.imread(card.gt() / "SEG/man_seg000.tif").shape
    found, res = base_of(well)
    cell_frames = sum(len(x[3]) for x in found)  # reference cell-frames

    errs = errors_of(well)
    sw = merge_swallowed(well)
    for e in errs:
        if e["kind"] == "merge":
            e["swallowed"] = sw.get((tuple(e["key"]), e["first"]), [])
        e["interior"] = min(e["y"], e["x"], H - e["y"], W - e["x"]) > d

    events = json.loads((ev_dir / "events.json").read_text()) if (ev_dir / "events.json").exists() else []

    ref_divs = set()
    if S.divides(card):
        rpar = T.parents(card.gt(card.reference) / "TRA/man_track.txt")
        rf_first = {}
        for x in found:
            for r, (ry, rx, _) in x[3].items():
                if r not in rf_first:
                    rf_first[r] = (x[0], ry, rx)
        for d_id in rpar:
            if d_id in rf_first:
                ref_divs.add(rf_first[d_id])

    hit_target, hit_win = set(), set()
    ev_target = ev_win = ev_true_div = 0
    for ev in events:
        y0, x0, y1, x1 = ev["crop"]
        f0, f1 = ev["frames"]
        foc = set(ev["focus"])
        has_t = has_in = False
        for idx, e in enumerate(errs):
            if e["first"] <= f1 and e["last"] >= f0 and x0 <= e["x"] <= x1 and y0 <= e["y"] <= y1:
                has_in = True
                hit_win.add(idx)
                owners = set(e["ids"]) | set(e.get("swallowed", []))
                if owners & foc:
                    has_t = True
                    hit_target.add(idx)
        ev_target += has_t
        ev_win += has_in
        if not has_in and ref_divs:
            if any(f0 - 1 <= f <= f1 + 1 and x0 <= x <= x1 and y0 <= y <= y1 for f, y, x in ref_divs):
                ev_true_div += 1

    # Inspect missed interior misses (whether full-lifetime / never detected)
    missed_int_miss_no_obs = 0
    missed_int_miss_tot = 0
    by_kind = {k: {"full": 0, "full_t": 0, "full_w": 0, "int": 0, "int_t": 0, "int_w": 0} for k in KINDS}
    for idx, e in enumerate(errs):
        k = e["kind"]
        ht = idx in hit_target
        hw = idx in hit_win
        by_kind[k]["full"] += 1
        by_kind[k]["full_t"] += ht
        by_kind[k]["full_w"] += hw
        if e["interior"]:
            by_kind[k]["int"] += 1
            by_kind[k]["int_t"] += ht
            by_kind[k]["int_w"] += hw
            if k == "miss" and not ht:
                missed_int_miss_tot += 1
                if not e["ids"]:
                    missed_int_miss_no_obs += 1

    return {
        "well": well,
        "frames": card.n_frames,
        "cell_frames": cell_frames,
        "events": len(events),
        "ev_target": ev_target,
        "ev_win": ev_win,
        "ev_true_div": ev_true_div,
        "by_kind": by_kind,
        "missed_int_miss_tot": missed_int_miss_tot,
        "missed_int_miss_no_obs": missed_int_miss_no_obs,
    }


def agg(rows):
    out = {
        "movies": len(rows),
        "frames": sum(r["frames"] for r in rows),
        "cell_frames": sum(r["cell_frames"] for r in rows),
        "events": sum(r["events"] for r in rows),
        "ev_target": sum(r["ev_target"] for r in rows),
        "ev_win": sum(r["ev_win"] for r in rows),
        "ev_true_div": sum(r["ev_true_div"] for r in rows),
        "missed_int_miss_tot": sum(r["missed_int_miss_tot"] for r in rows),
        "missed_int_miss_no_obs": sum(r["missed_int_miss_no_obs"] for r in rows),
        "by_kind": {k: {m: sum(r["by_kind"][k][m] for r in rows) for m in ("full", "full_t", "full_w", "int", "int_t", "int_w")} for k in KINDS},
    }
    for m in ("full", "full_t", "full_w", "int", "int_t", "int_w"):
        out[m] = sum(out["by_kind"][k][m] for k in KINDS)
    return out


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=ROOT / "work/agentic/v6/screener_eval.json")
    ap.add_argument("--md", type=Path, default=ROOT / "work/agentic/v6/screener_eval.md")
    args = ap.parse_args()

    col_movies = gather_test_movies()
    per_col = {}
    all_rows = []
    for col in COL_ORDER:
        rows = [evaluate_movie(w, ed) for w, ed in col_movies[col]]
        per_col[col] = rows
        all_rows.extend((col, r) for r in rows)

    groups = {col: agg(per_col[col]) for col in COL_ORDER}
    groups["In-Distribution (5 col.)"] = agg([r for col, r in all_rows if col in ID_COLS])
    groups["Zero-Shot OOD (2 col.)"] = agg([r for col, r in all_rows if col in OOD_COLS])
    groups["All 7 Collections"] = agg([r for _, r in all_rows])

    lines = []
    lines.append("# Endpoint Screener Evaluation (All 110 Held-Out Test Movies, 7 Collections)\n")
    lines.append("## Table 1: Per-Collection Recall, Precision, and Event Composition\n")
    lines.append("| Collection | Movies | Int. Err | Int. Target Rec. | Int. Win. Rec. | Full Err | Full Target Rec. | Full Win. Rec. | Events | Err. Prec. (Win.) | Clean True Div. | Residual FA | Events / 1k cell-fr |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in COL_ORDER + ["In-Distribution (5 col.)", "Zero-Shot OOD (2 col.)", "All 7 Collections"]:
        g = groups[name]
        fa = g["events"] - g["ev_win"] - g["ev_true_div"]
        ev_rate = 1000.0 * g["events"] / max(g["cell_frames"], 1)
        lines.append(
            f"| {name} | {g['movies']} | {g['int']} | {pct(g['int_t'], g['int']):.1f}% | {pct(g['int_w'], g['int']):.1f}% | "
            f"{g['full']} | {pct(g['full_t'], g['full']):.1f}% | {pct(g['full_w'], g['full']):.1f}% | "
            f"{g['events']} | {pct(g['ev_win'], g['events']):.1f}% ({pct(g['ev_target'], g['events']):.1f}%) | "
            f"{pct(g['ev_true_div'], g['events']):.1f}% | {pct(fa, g['events']):.1f}% | {ev_rate:.2f} |"
        )

    lines.append("\n## Table 2: Per-Error-Category Recall (Pooled Across All 7 Collections)\n")
    lines.append("| Error Category | Int. Err | Int. Target Rec. | Int. Win. Rec. | Full Err | Full Target Rec. | Full Win. Rec. |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    g_all = groups["All 7 Collections"]
    for k in KINDS:
        bk = g_all["by_kind"][k]
        lines.append(
            f"| {k} | {bk['int']} | {pct(bk['int_t'], bk['int']):.1f}% | {pct(bk['int_w'], bk['int']):.1f}% | "
            f"{bk['full']} | {pct(bk['full_t'], bk['full']):.1f}% | {pct(bk['full_w'], bk['full']):.1f}% |"
        )
    lines.append(
        f"| **Total** | **{g_all['int']}** | **{pct(g_all['int_t'], g_all['int']):.1f}%** | **{pct(g_all['int_w'], g_all['int']):.1f}%** | "
        f"**{g_all['full']}** | **{pct(g_all['full_t'], g_all['full']):.1f}%** | **{pct(g_all['full_w'], g_all['full']):.1f}%** |"
    )
    lines.append(
        f"\nNote on missed interior `miss` errors: {g_all['missed_int_miss_no_obs']}/{g_all['missed_int_miss_tot']} "
        f"({pct(g_all['missed_int_miss_no_obs'], g_all['missed_int_miss_tot']):.1f}%) of unflagged interior misses are "
        f"cells never detected on any frame (full-lifetime misses that produce zero track endpoints)."
    )

    md = "\n".join(lines) + "\n"
    print(md)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(md)
    args.json.write_text(json.dumps({"groups": groups, "per_movie": {col: per_col[col] for col in COL_ORDER}}, indent=1))


if __name__ == "__main__":
    main()
