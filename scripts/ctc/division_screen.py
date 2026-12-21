"""Can a real division of the tracker be told from a false one at all, from what the frames and masks around it hold?
A small classifier on hand-made features, sequences held out. The yes/no probe (probe_division.py) asked the agent model
the same question without training and got AUC 0.66 to 0.68; this is the other end: no images for a model to read, only
numbers a person would look at (do the daughters' areas add up to the mother's, do they lie where she was, was there a
cell under a daughter's mask before, does the mother round up, how long do the daughters live).

  python scripts/ctc/division_screen.py features     work/ctc/division_screen/features.tsv: every division of the
                                                         tracker in the 20 sequences (a parent with two or more daughters
                                                         in man_track.txt), labelled where the probe has a label (~1 min)
  python scripts/ctc/division_screen.py fit [--keep-scores]   LightGBM, trained on the 01 sequences and scored on the 02 sequences
                                                         and the other way round: AUC by dataset, next to the probe's;
                                                         work/ctc/division_screen/scores.tsv (held-out P(real) per division)
                                                         and <workspace of the sequence>/division_screen.json, {parent: P(real)},
                                                         which harness.prompt states with prompt.division_screen: true;
                                                         also the model of all 20 sequences (model.txt)
  python scripts/ctc/division_screen.py score --card <card>   the same file for a movie that is none of the 20 (the model
                                                         of all of them; no reference needed), e.g. cards/ctc_test/<seq>c.yaml

Label (probe_division.py, scripts/ctc/score.py): real when the tracker's division found a reference division or its
daughters lie on reference sisters; false when they lie on one cell, on no cell or on unrelated cells. The probe's
items are the divisions a window of the reference's run shows, outside the border band; the others have no label and
are scored only.
"""
import json, sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/ctc"))
W = ROOT / "work/ctc/division_screen"
DATA = ROOT / "data/ctc"


def features_of(seq, gt=None, frames=None):
    """One row of features per division of the tracker (a parent with two or more daughters in man_track.txt): of a
    sequence of data/ctc, labelled where the probe has a label, or of any tracking (gt: its directory with SEG and TRA,
    frames: the directory of its t###.tif), unlabelled."""
    import tifffile
    from scipy import ndimage
    from skimage.measure import regionprops
    known = {it["parent"]: it for it in map(json.loads, open(ROOT / "work/ctc/probe/items.jsonl")) if it["seq"] == seq} if gt is None else {}
    gt, frames = Path(gt or DATA / f"{seq}c_GT"), Path(frames or DATA / seq)
    trk = {i: (b, e, p) for i, b, e, p in (map(int, l.split()) for l in (gt / "TRA/man_track.txt").read_text().split("\n") if l.strip())}
    n = len(list((gt / "SEG").glob("man_seg*.tif")))
    kids = defaultdict(list)
    for i, (b, e, p) in trk.items():
        if p:
            kids[p].append(i)
    items = [{"id": f"{seq}:{p}", "dataset": seq[:-2], "parent": p, "daughters": sorted(ds, key=lambda d: (trk[d][0], d)), "b": min(trk[d][0] for d in ds),
              "real": known[p]["real"] if p in known else None, "kind": known[p]["kind"] if p in known else ""}
             for p, ds in sorted(kids.items()) if len(ds) >= 2 and p in trk]

    @lru_cache(maxsize=24)
    def lab(f):
        return tifffile.imread(gt / "SEG" / f"man_seg{f:03d}.tif")

    @lru_cache(maxsize=24)
    def img(f):                                   # robust z-score of the frame: (I - median) / (1.48 MAD)
        a = tifffile.imread(frames / f"t{f:03d}.tif").astype(np.float32)
        while a.ndim > 2:
            a = a[0]
        med = np.median(a); mad = np.median(np.abs(a - med)) * 1.4826 + 1e-6
        return (a - med) / mad

    def obj(f, i, pad=40):
        """(mask in a padded box, box origin, area, centroid) of label i in frame f, None when it has no mask there."""
        if not 0 <= f < n:
            return None
        L = lab(f)
        ys, xs = np.nonzero(L == i)
        if not len(ys):
            return None
        y0, x0 = max(ys.min() - pad, 0), max(xs.min() - pad, 0)
        y1, x1 = min(ys.max() + pad + 1, L.shape[0]), min(xs.max() + pad + 1, L.shape[1])
        return {"m": L[y0:y1, x0:x1] == i, "box": (y0, x0, y1, x1), "area": len(ys), "c": np.array([ys.mean(), xs.mean()])}

    def inten(f, o):
        y0, x0, y1, x1 = o["box"]
        return float(img(f)[y0:y1, x0:x1][o["m"]].mean())

    def shape(o):
        p = regionprops(o["m"].astype(np.uint8))[0]
        return p.eccentricity, p.solidity

    rows = []
    for it in items:
        p, ds, b = it["parent"], it["daughters"], it["b"]
        e = trk[p][1]
        M = obj(e, p)
        D = [(d, obj(trk[d][0], d)) for d in ds]
        D = [(d, o) for d, o in D if o is not None]
        if M is None or len(D) < 2:
            continue
        D = sorted(D, key=lambda x: (trk[x[0]][0], -x[1]["area"]))[:2]
        (d1, o1), (d2, o2) = D
        r = np.sqrt(M["area"] / np.pi)
        dist = lambda a, c: float(np.hypot(*(a - c)) / r)
        Lm = lab(e)
        def on_mother(d, o):                      # share of the daughter's first mask that lies on the mother's last mask
            ys, xs = np.nonzero(lab(trk[d][0]) == d)
            under = Lm[ys, xs]
            other = under[(under != p) & (under > 0)]
            zz = img(e)[ys, xs][under != p]       # what was under the rest of it in the mother's last frame
            return float((under == p).mean()), float(len(other) / len(under)), float(zz.mean()) if len(zz) else 0.0
        (m1, x1_, z1), (m2, x2_, z2) = on_mother(d1, o1), on_mother(d2, o2)
        ys, xs = np.nonzero(Lm == p)
        cover = float(np.isin(lab(trk[d1][0])[ys, xs], [d1]).mean() + np.isin(lab(trk[d2][0])[ys, xs], [d2]).mean())
        early = obj(e - 4, p) or obj(e - 2, p)
        zm, zd1, zd2 = inten(e, M), inten(trk[d1][0], o1), inten(trk[d2][0], o2)
        ecc_m, sol_m = shape(M); ecc1, _ = shape(o1); ecc2, _ = shape(o2)
        later = [(obj(trk[d1][0] + 2, d1), obj(trk[d2][0] + 2, d2))]
        apart = dist(later[0][0]["c"], later[0][1]["c"]) if later[0][0] and later[0][1] else np.nan
        near = 0                                  # other tracks that end within two frames before b near the mother
        for i, (bi, ei, _) in trk.items():
            if i != p and b - 3 <= ei < b:
                o = obj(ei, i, pad=0)
                near += o is not None and dist(o["c"], M["c"]) < 4
        a1, a2 = sorted((o1["area"], o2["area"]), reverse=True)
        rows.append({
            "id": it["id"], "seq": seq, "dataset": it["dataset"], "real": -1 if it["real"] is None else int(it["real"]), "kind": it["kind"],
            "area_m": M["area"], "sum_ratio": (a1 + a2) / M["area"], "big_ratio": a1 / M["area"], "small_ratio": a2 / M["area"], "pair_ratio": a2 / a1,
            "dist_near": min(dist(o1["c"], M["c"]), dist(o2["c"], M["c"])), "dist_far": max(dist(o1["c"], M["c"]), dist(o2["c"], M["c"])),
            "dist_pair": dist(o1["c"], o2["c"]), "dist_mid": dist((o1["c"] + o2["c"]) / 2, M["c"]), "apart_later": apart,
            "on_mother_hi": max(m1, m2), "on_mother_lo": min(m1, m2), "mother_covered": cover,
            "on_other_hi": max(x1_, x2_), "z_before_hi": max(z1, z2), "z_before_lo": min(z1, z2),
            "gap": trk[d1][0] - e - 1, "stagger": trk[d2][0] - trk[d1][0], "n_daughters": len(ds),
            "len_m": e - trk[p][0] + 1, "len_d_min": min(trk[d][1] - trk[d][0] + 1 for d, _ in D), "len_d_max": max(trk[d][1] - trk[d][0] + 1 for d, _ in D),
            "area_trend": M["area"] / early["area"] if early else np.nan, "z_m": zm, "z_trend": zm - inten(max(e - 4, trk[p][0]), early) if early else np.nan,
            "z_d_hi": max(zd1, zd2), "z_d_lo": min(zd1, zd2), "z_d_minus_m": (zd1 + zd2) / 2 - zm,
            "ecc_m": ecc_m, "sol_m": sol_m, "ecc_d_hi": max(ecc1, ecc2), "ecc_d_lo": min(ecc1, ecc2), "ends_near": near, "t_rel": b / n})
    return rows


def features():
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    seqs = [l.split("\t")[0] for l in (DATA / "manifest.tsv").read_text().strip().split("\n")[1:]]
    with ProcessPoolExecutor(20) as ex:
        rows = [r for rs in ex.map(features_of, seqs) for r in rs]
    W.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(W / "features.tsv", sep="\t", index=False)
    print(f"{len(df)} divisions of the tracker ({int((df.real == 1).sum())} real, {int((df.real == 0).sum())} false, "
          f"{int((df.real < 0).sum())} without a label) -> {W / 'features.tsv'}")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


def fit(keep=False):
    """keep: leave scores.tsv and the sequences' division_screen.json as they are (prompts already made from them stay
    true to the files) and write only the model of all 20 sequences."""
    import lightgbm as lgb, pandas as pd
    df = pd.read_csv(W / "features.tsv", sep="\t")
    X = [c for c in df.columns if c not in ("id", "seq", "dataset", "real", "kind")]
    df["fold"] = df.seq.str[-2:]
    df["p_real"] = np.nan
    # false divisions that look like real ones the reference does not record (stored CTC reference metadata):
    # their label is in doubt, so the screen is not trained on them, and its numbers are given with and without them
    un = ROOT / "work/ctc/unrecorded.json"
    sus = {f"{x['seq']}:{x['parent']}" for x in json.loads(un.read_text())["false"] if x["tag"].startswith("unrecorded")} if un.exists() else set()
    df["doubt"] = df.id.isin(sus) & (df.real == 0)
    gains = defaultdict(float)
    for test in ("02", "01"):
        tr, te = df[(df.fold != test) & (df.real >= 0) & ~df.doubt], df[df.fold == test]
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0)
        m.fit(tr[X], tr.real)
        df.loc[te.index, "p_real"] = m.predict_proba(te[X])[:, 1]
        for f, g in zip(X, m.booster_.feature_importance("gain")):
            gains[f] += g
    full = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0)
    tr = df[(df.real >= 0) & ~df.doubt]
    full.fit(tr[X], tr.real)                          # every labelled division of the 20 sequences: for other movies (score)
    full.booster_.save_model(str(W / "model.txt"))
    (W / "model_features.json").write_text(json.dumps(X))
    probe = {}
    for name in ("base", "track10ctc"):
        f = ROOT / f"work/ctc/probe/{name}.jsonl"
        if f.exists():
            probe[name] = {r["id"]: r.get("p_yes") for r in map(json.loads, open(f))}
            df[name] = df.id.map(probe[name])
    import yaml
    if not keep:
        df[["id", "seq", "dataset", "real", "kind", "doubt", "p_real"] + list(probe)].to_csv(W / "scores.tsv", sep="\t", index=False)
    for seq, d in df.groupby("seq"):                 # where the prompt reads them (harness.prompt, prompt.division_screen)
        ws = ROOT / yaml.safe_load(open(ROOT / f"cards/ctc/{seq}c.yaml"))["paths"]["workspace"]
        if not keep:
            (ws / "division_screen.json").write_text(json.dumps({int(i.split(":")[1]): round(float(p), 2) for i, p in zip(d.id, d.p_real)}))
    df = df[df.real >= 0]

    def line(label, d):
        if len(d) < 5:
            return
        say = d.p_real >= 0.5
        tpr = say[d.real == 1].mean() if (d.real == 1).any() else np.nan
        tnr = (~say[d.real == 0]).mean() if (d.real == 0).any() else np.nan
        pr = "".join(f"  {k} {auc(d.real[d[k].notna()], d[k][d[k].notna()]):4.2f}" for k in probe)
        print(f"  {label:34s} n {len(d):5d} (real {int(d.real.sum()):4d})  AUC {auc(d.real, d.p_real):4.2f}  real kept {tpr:4.2f}  false denied {tnr:4.2f}  balanced {np.nanmean([tpr, tnr]):4.2f}   probe AUC:{pr}")
    print(f"held out by sequence number (trained on the 01 sequences for the 02 ones, and the other way round; not trained on the "
          f"{int(df.doubt.sum())} false divisions whose label is in doubt):")
    line("all, labels as the reference has them", df)
    d = df[df.doubt]
    print(f"  the {len(d)} in doubt: called real {(d.p_real >= 0.5).mean():4.2f} (the other false ones: {(df[(df.real == 0) & ~df.doubt].p_real >= 0.5).mean():4.2f})")
    df = df[~df.doubt]
    print("without those in doubt:")
    line("all", df)
    line("the 02 sequences (trained on 01)", df[df.fold == "02"])
    line("the 01 sequences (trained on 02)", df[df.fold == "01"])
    for ds, d in df.groupby("dataset"):
        line(ds, d)
    for k, d in df.groupby("kind"):
        print(f"  kind {k:10s} n {len(d):5d}  called real {(d.p_real >= 0.5).mean():4.2f}")
    top = sorted(gains.items(), key=lambda kv: -kv[1])[:12]
    print("features by gain:", ", ".join(f"{f} {g / sum(gains.values()):.0%}" for f, g in top))


def score(card_path):
    """<workspace of the card>/division_screen.json for a movie that is none of the 20 sequences: the model of all of
    them (fit) on the divisions of the card's tracking. Needs no reference."""
    import lightgbm as lgb, pandas as pd
    from harness import config as cfg
    cfg.use(card_path, ROOT / "policies/default.yaml")
    card = cfg.card()
    if (card.workspace / "division_screen.json").exists() and card.data_dir == DATA:
        sys.exit(f"{card.sequence}: one of the 20 sequences; its held-out scores are written by fit")
    rows = features_of(card.sequence, card.gt(), card.images_dir)
    out = {}
    if rows:
        df = pd.DataFrame(rows)
        m = lgb.Booster(model_file=str(W / "model.txt"))
        out = {int(i.split(":")[1]): round(float(p), 2) for i, p in zip(df.id, m.predict(df[json.loads((W / "model_features.json").read_text())]))}
    card.workspace.mkdir(parents=True, exist_ok=True)
    (card.workspace / "division_screen.json").write_text(json.dumps(out))
    print(f"{card.sequence}: {len(out)} divisions of the tracker rated, {sum(v >= 0.5 for v in out.values())} at 0.5 or more -> {card.workspace / 'division_screen.json'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "features": features()
    elif cmd == "fit": fit(keep="--keep-scores" in sys.argv)
    elif cmd == "score" and len(sys.argv) > 2: score(sys.argv[sys.argv.index("--card") + 1] if "--card" in sys.argv else sys.argv[2])
    else: print(__doc__)
