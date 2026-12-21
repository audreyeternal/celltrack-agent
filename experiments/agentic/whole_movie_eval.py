"""Evaluate whole-movie tracking across all 110 held-out test movies of all 7 benchmark collections
(ComplexEye, CTC 02, DeepSea, DNN, TOIAM, B. subtilis OOD, EpiCure OOD) using:
  1) Official CTC & MOT metrics via py-ctcmetrics:
     TRA, AOGM, DET, LNK, SEG, OP_CTB, HOTA, CHOTA, IDF1, MOTA, CT, TF, BC(0), BC(2)
  2) Event-level whole-movie error taxonomy (harness.eval.taxonomy / harness.agentic.score):
     total errors and per-category counts (merge, split, miss, artifact, break, wrong link,
     missed division, false division)

Compares:
  - tracker      : Initial Cellpose-SAM + Trackastra
  - kitge        : Non-agentic KIT-GE baseline (falls back to tracker on movies where KIT-GE did not produce output)
  - agent_dpo_r1   : Agent-DPO (Round 1 whole-movie composition)
  - agent_dpo_r1r2 : Agent-DPO (Round 1 + Round 2 whole-movie composition)

Caches per-movie CTC & taxonomy metrics under work/agentic/compose/_eval_cache/ keyed by mtime.

Usage:
  python experiments/agentic/whole_movie_eval.py [--jobs 24] [--collections ...]
      [--json work/agentic/v6/whole_movie_eval.json] [--md work/agentic/v6/whole_movie_eval.md]
  --methods tracker kitge agent_dpo_r1 agent_dpo_r1r2 run:<name> run:<name>_r2pair:
      score any whole_movie_all.py --name run alongside the baselines.
"""
import argparse
import csv
import json
import os
import pickle
import sys
import tempfile
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "output/envs/ctcmetrics"))

from scripts.eval.ctc_metrics import gapless
from harness import config as cfg
from harness.agentic import score as S
from harness.eval import taxonomy as T

CTC_KEYS = [
    "Valid", "TRA", "AOGM", "DET", "LNK", "SEG", "OP_CSB", "OP_CTB",
    "CHOTA", "HOTA", "IDF1", "MOTA", "CT", "TF", "BC(0)", "BC(2)",
    "gt_divisions", "tp_div(2)", "fp_div(2)", "fn_div(2)",
]
KINDS = list(T.SEG_KINDS) + list(T.LINK_KINDS)
COL_ORDER = ["ComplexEye", "CTC 02", "DeepSea", "DNN", "TOIAM", "B. subtilis", "EpiCure"]
ID_COLS = {"ComplexEye", "CTC 02", "DeepSea", "DNN", "TOIAM"}
OOD_COLS = {"B. subtilis", "EpiCure"}
CACHE_DIR = ROOT / "work/agentic/compose/_eval_cache"
TAX_CACHE = ROOT / "work/agentic/cache"


def gather_all_test_movies():
    split_rows = list(csv.DictReader(open(ROOT / "experiments/agentic/collection_config/split.tsv"), delimiter="\t"))
    return {
        "ComplexEye": ["01_A1c", "01_A2c", "01_A3c"],
        "CTC 02": sorted(p.stem for p in (ROOT / "cards/ctc").glob("*02c.yaml")),
        "DeepSea": [r["tracking"] for r in split_rows if r["collection"] == "deepsea" and r["role"].startswith("test")],
        "DNN": [r["tracking"] for r in split_rows if r["collection"] == "dnn" and r["role"].startswith("test")],
        "TOIAM": ["03tf", "04tf"],
        "B. subtilis": sorted(p.stem for p in (ROOT / "cards/ood_bsub").glob("*.yaml")),
        "EpiCure": sorted(p.stem for p in (ROOT / "cards/ood_epicure").glob("*.yaml")),
    }


def tracking_dir(well: str, method: str, card):
    if method == "tracker":
        return card.gt(), True
    if method == "kitge":
        p = ROOT / "work/agentic/v6/baselines/kitge" / well
        return (p, True) if (p / "TRA/man_track.txt").exists() else (card.gt(), False)
    if method == "agent_dpo_r1":
        p = ROOT / "work/agentic/compose" / f"{well}_agent_dpo"
        return (p, True) if (p / "TRA/man_track.txt").exists() else (None, False)
    if method == "agent_dpo_r1r2":
        p = ROOT / "work/agentic/compose" / f"{well}_agent_dpo_r2pair"
        return (p, True) if (p / "TRA/man_track.txt").exists() else (None, False)
    if method.startswith("run:"):       # any whole-movie run: work/agentic/compose/<movie>_<name>
        p = ROOT / "work/agentic/compose" / f"{well}_{method[4:]}"
        return (p, True) if (p / "TRA/man_track.txt").exists() else (None, False)
    raise ValueError(method)


def prepare_4digit_pair(res: Path, gt: Path, tmp_res: Path, tmp_gt: Path):
    """Run gapless() into tmp_res with fixed 4-digit mask filenames (mask0000.tif..) so py-ctcmetrics'
    lexicographic parse_masks() never misorders frames >= 1000 (e.g. BF-C2DL-HSC02c 1764f, MuSC02c 1376f).
    If gt also has >= 1000 frames with mixed 3/4-digit names, symlink gt into tmp_gt with 4-digit names."""
    gaps = gapless(res, tmp_res)
    # Normalize res mask names to 4 digits if any frame >= 1000
    res_masks = list(tmp_res.glob("mask*.tif"))
    need_4d = any(len(p.stem[4:]) >= 4 for p in res_masks)
    if need_4d:
        for p in res_masks:
            t = int(p.stem[4:])
            new_p = tmp_res / f"mask{t:04d}.tif"
            if new_p != p:
                p.rename(new_p)
        # Also normalize gt SEG and TRA into tmp_gt with 4-digit names
        for sub, pref in (("SEG", "man_seg"), ("TRA", "man_track")):
            src_sub = gt / sub
            if not src_sub.exists():
                continue
            dst_sub = tmp_gt / sub
            dst_sub.mkdir(parents=True, exist_ok=True)
            for p in src_sub.iterdir():
                if p.suffix == ".tif" and p.name.startswith(pref):
                    t = int(p.stem[len(pref):])
                    os.symlink(p.resolve(), dst_sub / f"{pref}{t:04d}.tif")
                else:
                    os.symlink(p.resolve(), dst_sub / p.name)
        return gaps, tmp_gt
    return gaps, gt


def eval_one(job):
    col, well, method, res_str, gt_str, native = job
    from ctc_metrics.scripts.evaluate import evaluate_sequence

    res = Path(res_str)
    gt = Path(gt_str)
    mtime = (res / "TRA/man_track.txt").stat().st_mtime
    cfile = CACHE_DIR / f"{well}__{method}.json"
    if cfile.exists():
        try:
            cached = json.loads(cfile.read_text())
            if abs(cached.get("mtime", 0) - mtime) < 1e-3 and cached.get("res") == res_str and cached.get("ctc", {}).get("Valid") == 1:
                return col, well, method, cached
        except Exception:
            pass

    # 1. Official py-ctcmetrics (threads=1 to avoid OpenMP deadlocks inside ProcessPoolExecutor)
    ctc = {}
    ctc_err = None
    gaps = 0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_res = Path(tmp) / "res"
            tmp_gt = Path(tmp) / "gt"
            tmp_res.mkdir()
            gaps, gt_use = prepare_4digit_pair(res, gt, tmp_res, tmp_gt)
            old_out = sys.stdout
            sys.stdout = open(os.devnull, "w")
            try:
                r = evaluate_sequence(str(tmp_res), str(gt_use), threads=1)
            finally:
                sys.stdout.close()
                sys.stdout = old_out
        for k in CTC_KEYS:
            v = r.get(k)
            if isinstance(v, (np.floating, float)) and np.isnan(v):
                v = None
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            ctc[k] = v
    except Exception as e:
        ctc_err = str(e)

    # 2. Event-level taxonomy errors
    card = cfg.Card(cfg.find_card(well))
    if method == "tracker":
        found = S.base_findings(card, TAX_CACHE, workers=1)
        res_tax = S.classify(card, found)
    else:
        found = [T._findings_of_files((f, str(res / "SEG"), str(gt / "SEG"))) for f in range(card.n_frames)]
        par = T.parents(res / "TRA/man_track.txt") if S.divides(card) else None
        res_tax = S.classify(card, found, par)

    tax_counts = {k: sum(1 for e in res_tax["seg"] if e[0] == k) for k in T.SEG_KINDS}
    tax_counts |= {k: sum(1 for e in res_tax["link"] if e[0] == k) for k in S.link_kinds(card)}
    tax_counts["total"] = sum(tax_counts.values())

    rec = {
        "col": col,
        "well": well,
        "method": method,
        "native": native,
        "res": res_str,
        "mtime": mtime,
        "gaps": gaps,
        "ctc": ctc,
        "ctc_err": ctc_err,
        "errors": tax_counts,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfile.write_text(json.dumps(rec, indent=1))
    return col, well, method, rec


def summarize(records):
    n = len(records)
    if not n:
        return None
    valid = [r for r in records if r["ctc"].get("Valid") == 1]
    def avg(k):
        vs = [r["ctc"][k] for r in valid if r["ctc"].get(k) is not None]
        return float(np.mean(vs)) if vs else None
    tot_aogm = float(sum(r["ctc"]["AOGM"] for r in valid if r["ctc"].get("AOGM") is not None))
    tot_err = sum(r["errors"]["total"] for r in records)
    by_kind = {k: sum(r["errors"].get(k, 0) for r in records) for k in KINDS}
    return {
        "n": n,
        "valid": len(valid),
        "native": sum(1 for r in records if r["native"]),
        "total_errors": tot_err,
        "errors_by_kind": by_kind,
        "AOGM_sum": tot_aogm,
        "TRA": avg("TRA"),
        "DET": avg("DET"),
        "LNK": avg("LNK"),
        "SEG": avg("SEG"),
        "OP_CTB": avg("OP_CTB"),
        "CHOTA": avg("CHOTA"),
        "HOTA": avg("HOTA"),
        "IDF1": avg("IDF1"),
        "MOTA": avg("MOTA"),
        "CT": avg("CT"),
        "TF": avg("TF"),
        "BC(2)": avg("BC(2)"),
    }


def fmt(v, d=4):
    return "--" if v is None else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--collections", nargs="+", default=COL_ORDER)
    ap.add_argument("--methods", nargs="+", default=["tracker", "kitge", "agent_dpo_r1", "agent_dpo_r1r2"])
    ap.add_argument("--json", type=Path, default=ROOT / "work/agentic/v6/whole_movie_eval.json")
    ap.add_argument("--md", type=Path, default=ROOT / "work/agentic/v6/whole_movie_eval.md")
    args = ap.parse_args()

    col_movies = gather_all_test_movies()
    jobs = []
    missing = []
    for col in args.collections:
        for well in col_movies[col]:
            card = cfg.Card(cfg.find_card(well))
            gt = card.gt(card.reference)
            for m in args.methods:
                res, native = tracking_dir(well, m, card)
                if res is None:
                    missing.append((col, well, m))
                else:
                    jobs.append((col, well, m, str(res), str(gt), native))

    print(f"Evaluating {len(jobs)} (movie, method) trackings ({len(missing)} missing) with {args.jobs} workers...", flush=True)
    results = defaultdict(lambda: defaultdict(list))  # col -> method -> [rec]
    per_movie = defaultdict(dict)

    with ProcessPoolExecutor(args.jobs) as ex:
        for i, (col, well, method, rec) in enumerate(ex.map(eval_one, jobs), 1):
            results[col][method].append(rec)
            per_movie[well][method] = rec
            if i % 25 == 0 or i == len(jobs):
                print(f"  [{i}/{len(jobs)}] done", flush=True)

    # Check invalid
    invalids = [(w, m, r["ctc_err"], r["ctc"].get("Valid")) for w, md in per_movie.items() for m, r in md.items() if r["ctc"].get("Valid") != 1]
    if invalids:
        print(f"WARNING: {len(invalids)} invalid CTC trackings:", invalids[:10], flush=True)

    # Build summary tables
    M_LABEL = {
        "tracker": "Initial Tracker",
        "kitge": "KIT-GE",
        "agent_dpo_r1": "Agent-DPO (R1)",
        "agent_dpo_r1r2": "Agent-DPO (R1+R2)",
    }

    groups = {}
    for col in args.collections:
        groups[col] = {m: summarize(results[col][m]) for m in args.methods}

    # Pooled groups (movie-averaged over all valid movies; also collection-macro-averaged)
    for gname, cset in [
        ("In-Distribution (5 col.)", ID_COLS),
        ("Zero-Shot OOD (2 col.)", OOD_COLS),
        ("All 7 Collections (movie avg)", set(COL_ORDER)),
    ]:
        present = [c for c in args.collections if c in cset]
        if present:
            groups[gname] = {m: summarize([r for c in present for r in results[c][m]]) for m in args.methods}

    # Collection-macro-average across all 7 collections
    if set(args.collections) == set(COL_ORDER):
        macro = {}
        for m in args.methods:
            cs = [groups[c][m] for c in COL_ORDER if groups[c][m]]
            if not cs:
                macro[m] = None
                continue
            def mavg(k):
                vs = [x[k] for x in cs if x.get(k) is not None]
                return float(np.mean(vs)) if vs else None
            macro[m] = {
                "n": sum(x["n"] for x in cs),
                "valid": sum(x["valid"] for x in cs),
                "total_errors": sum(x["total_errors"] for x in cs),
                "AOGM_sum": sum(x["AOGM_sum"] for x in cs),
                **{k: mavg(k) for k in ("TRA", "DET", "LNK", "SEG", "OP_CTB", "CHOTA", "HOTA", "IDF1", "MOTA", "CT", "TF", "BC(2)")},
            }
        groups["All 7 Collections (col. macro)"] = macro

    lines = ["# Whole-Movie End-to-End Proofreading Evaluation (All 7 Collections)\n"]
    lines.append("| Collection | Method | Movies | Errors ↓ | AOGM ↓ | TRA ↑ | DET ↑ | LNK ↑ | SEG ↑ | CHOTA ↑ | IDF1 ↑ | CT ↑ | TF ↑ | BC(2) ↑ |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    order_out = list(args.collections) + [
        g for g in ["In-Distribution (5 col.)", "Zero-Shot OOD (2 col.)", "All 7 Collections (movie avg)", "All 7 Collections (col. macro)"]
        if g in groups
    ]
    for gname in order_out:
        for idx, m in enumerate(args.methods):
            s = groups[gname].get(m)
            if not s:
                continue
            cname = gname if idx == 0 else ""
            lines.append(
                f"| {cname} | {M_LABEL.get(m, m)} | {s['valid']}/{s['n']} | {s['total_errors']} | {s['AOGM_sum']:,.0f} | "
                f"{fmt(s['TRA'])} | {fmt(s['DET'])} | {fmt(s['LNK'])} | {fmt(s['SEG'])} | {fmt(s['CHOTA'])} | "
                f"{fmt(s['IDF1'])} | {fmt(s['CT'])} | {fmt(s['TF'])} | {fmt(s['BC(2)'])} |"
            )

    md = "\n".join(lines) + "\n"
    print("\n" + md)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(md)
    args.json.write_text(json.dumps({"groups": groups, "per_movie": dict(per_movie), "missing": missing, "invalids": invalids}, indent=1))


if __name__ == "__main__":
    main()
