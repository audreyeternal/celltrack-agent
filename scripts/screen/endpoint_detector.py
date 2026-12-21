"""Endpoint detector: almost every tracking error lies next to a track that ends or starts inside the image (merge,
split, miss, artifact, break: 74-98% of each kind on the ComplexEye wells), so every interior track end and start is
an alarm, and a classifier says which kind of error it is (or none). Features come from the tracking alone, in the
units of the card, so nothing depends on the imaging modality:
  partner   the break pair model's best score for this end or start (scripts/screen/break_detector.py, out of fold), and
            that candidate's distance, gap and how many candidates there are;
  cover     how much of this mask's place is covered by other masks on the other side (the next frame for an end, the
            previous for a start), and how much that mask's area changed (a cell swallowed by a neighbour, a fragment
            split off a mask);
  track     length, total displacement, mean step, area against the well's median cell area;
  context   nearest other mask, masks within 1.5 d, distance to the image border.
Labels: the kind of the nearest error (harness.eval.taxonomy; work/screen/error_points, scripts/screen/error_points.py)
within one frame and R_D cell diameters, else none. One multi-class LightGBM, leave-one-well-out (training wells by
the other training wells, test wells by all training wells).

  python scripts/screen/endpoint_detector.py features --card cards/complexeye/<well>.yaml --dir work/screen/break_detector10 --out <dir>
  python scripts/screen/endpoint_detector.py detect --dir <dir> --pairs-dir work/screen/break_detector10
  python scripts/screen/detector_eval.py --wells ... --alarms '<dir>/alarms_{well}.json'
  python scripts/screen/endpoint_detector.py anchors --card cards/complexeye/<well>.yaml   -> <workspace>/anchors_endpoint10.json
The learned detectors use the original 13-well split, with weights in work/screen/endpoint_detector10 and work/screen/break_detector10.
With --embed (after scripts/screen/endpoint_embed.py) it adds image features from a general pretrained encoder: how alike
the endpoint's mask looks to the same place on the other side, to its likely partner, to its nearest neighbour, and
to a typical cell of the same well; the alarms go to alarms_embed_<well>.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, tifffile, yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
TRAIN = ["08_C4z", "04_G8z", "02_F2z", "08_D7c", "17_C8c", "03_F2c", "08_A7c", "08_H4c", "09_A1c", "02_F8c"]
TEST = ["01_A1c", "01_A2c", "01_A3c"]
KINDS = ["none", "merge", "split", "miss", "artifact", "break", "wrong link"]
R_D = 1.5
TRACK_FEATS = ["is_end", "cover_other", "cover_area_change", "cover_n", "len", "disp_d", "step_mean", "area_rel",
               "area_change_end", "nn_d", "n_near", "border_d"]
PAIR_FEATS = ["p_best", "p_second", "n_cand", "best_dist_d", "best_gap"]
N_PC = 16
EMBED_FEATS = (["cos_other", "cos_partner", "cos_neighbor", "typical_z"] + [f"pc_here{i}" for i in range(N_PC)]
               + [f"pc_change{i}" for i in range(N_PC)])   # scripts/screen/endpoint_embed.py


def _frame_cells(args):
    t, path = args
    from skimage.measure import regionprops
    return [(t, int(p.label), p.centroid[0], p.centroid[1], p.area) for p in regionprops(tifffile.imread(path))]


def cell_table(c, seg_dir):
    """Every tracker mask per frame: t, id, centroid y x, area in the card's median cell area, read off the SEG masks."""
    from multiprocessing import Pool
    files = sorted(seg_dir.glob("man_seg*.tif"))
    with Pool(16) as pool:
        rows = [r for fr in pool.map(_frame_cells, [(int(f.stem[7:]), f) for f in files]) for r in fr]
    cells = pd.DataFrame(rows, columns=["t", "id", "y", "x", "area"])
    cells["area"] /= float(c["measured"]["cell_area_px"]["median"])
    return cells


def features(a):
    from harness import config as cfg
    cfg.use(a.card, ROOT / "policies/default.yaml"); card = cfg.card()
    c = yaml.safe_load(open(a.card)); seq = c["paths"]["sequence"]
    d = float(c["measured"]["diameter_px"]); step = float(c["measured"]["step_px"]["p99"])
    seg_dir = card.gt() / "SEG"
    E = pd.read_parquet(a.dir / f"ends_{seq}.parquet")
    cells = cell_table(c, seg_dir)
    med_area = cells.area.median()
    by_id = {i: g.sort_values("t") for i, g in cells.groupby("id")}
    by_t = {t: g for t, g in cells.groupby("t")}
    H, W = tifffile.imread(seg_dir / "man_seg000.tif").shape
    rows = []
    need = {}
    for k, (tr, t, y, x, side) in enumerate(E.itertuples(index=False)):
        need.setdefault(t, []).append(k)
    cache = {}
    def lab(f):
        if f not in cache:
            if len(cache) > 6: cache.pop(min(cache))
            cache[f] = tifffile.imread(seg_dir / f"man_seg{f:03d}.tif")
        return cache[f]
    out = [None] * len(E)
    for t in sorted(need):
        for k in need[t]:
            tr, _, y, x, side = E.iloc[k]
            other = t + 1 if side == "end" else t - 1
            m = lab(t) == tr
            o = lab(other)[m]; o = o[(o > 0) & (o != tr)]
            cov = o.size / max(1, m.sum())
            ids, cnt = np.unique(o, return_counts=True)
            cover_change = 0.0
            if len(ids):
                j = int(ids[cnt.argmax()]); g = by_id.get(j)
                if g is not None:
                    a_other = g.area[g.t == other].values; a_here = g.area[g.t == t].values
                    if len(a_other) and len(a_here): cover_change = float(np.log(a_other[0] / a_here[0]))
            g = by_id[tr]
            span = g.t.max() - g.t.min() + 1
            disp = np.hypot(g.y.values[-1] - g.y.values[0], g.x.values[-1] - g.x.values[0]) / d
            steps = np.hypot(np.diff(g.y.values), np.diff(g.x.values)) / step if len(g) > 1 else np.array([0.0])
            here = g[g.t == t]
            area_end = float(here.area.iloc[0]) if len(here) else med_area
            near = g[(g.t - t).abs() <= 3]
            ach = float(np.log(near.area.values[-1] / near.area.values[0])) if len(near) > 1 else 0.0
            if side == "start": ach = -ach
            nb = by_t[t]; nb = nb[nb.id != tr]
            dist = np.hypot(nb.y.values - y, nb.x.values - x) / d if len(nb) else np.array([99.0])
            out[k] = dict(well=seq, track=int(tr), t=int(t), y=float(y), x=float(x), side=side, is_end=int(side == "end"),
                          cover_other=cov, cover_area_change=cover_change, cover_n=len(ids), len=span, disp_d=disp,
                          step_mean=float(steps.mean()), area_rel=area_end / med_area, area_change_end=ach,
                          nn_d=float(dist.min()), n_near=int((dist <= 1.5).sum()), border_d=min(y, x, H - y, W - x) / d)
    F = pd.DataFrame(out) if out else pd.DataFrame(columns=["well", "track", "t", "y", "x", "side"])  # no interior ends or starts
    # labels: the nearest error within one frame and R_D diameters
    pp = ROOT / f"work/screen/error_points/{seq}.parquet"   # errors by cause; none for a new well
    P = pd.read_parquet(pp) if pp.exists() else pd.DataFrame(columns=["ev", "t", "y", "x", "kind"])
    pt = {t: g for t, g in P.groupby("t")}
    kind = []
    for t, y, x, side in zip(F.t, F.y, F.x, F.side):
        fr = (t, t + 1) if side == "end" else (t - 1, t)
        g = pd.concat([pt[f] for f in fr if f in pt]) if any(f in pt for f in fr) else None
        if g is None: kind.append("none"); continue
        dd = np.hypot(g.y.values - y, g.x.values - x)
        kind.append(g.kind.values[dd.argmin()] if dd.min() <= R_D * d else "none")
    F["kind"] = kind
    a.out.mkdir(parents=True, exist_ok=True)
    F.to_parquet(a.out / f"endpoints_{seq}.parquet")
    print(seq, len(F), "endpoints", F.kind.value_counts().to_dict())


def pair_scores(pairs_dir):
    """Out-of-fold pair scores of scripts/screen/break_detector.py's model: training wells by the other training wells."""
    import lightgbm as lgb
    from break_detector import FEATS
    data = {w: pd.read_parquet(pairs_dir / f"pairs_{w}.parquet") for w in TRAIN + TEST}
    params = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, verbose=-1, num_threads=16)
    def train(ws):
        df = pd.concat([data[w] for w in ws])
        return lgb.train(params, lgb.Dataset(df[FEATS].astype(float), df.label.astype(int)), num_boost_round=200)
    full = train(TRAIN)
    full.save_model(str(pairs_dir / "pair_model.txt"))
    for w in TRAIN + TEST:
        m = train([x for x in TRAIN if x != w]) if w in TRAIN else full
        data[w]["p"] = m.predict(data[w][FEATS].astype(float)) if len(data[w]) else []
    return data


def partner_feats(F, P):
    """The best candidate partner of each endpoint (P: the break detector's pairs with their score p)."""
    best = {}
    for side, key in (("end", "t1"), ("start", "t2")):
        for tr, g in (P.groupby(key) if len(P) else ()):   # no candidate pairs
            g = g.sort_values("p", ascending=False)
            best[(side, int(tr))] = (g.p.iloc[0], g.p.iloc[1] if len(g) > 1 else 0.0, len(g), g.dist_d.iloc[0], g.gap.iloc[0],
                                     int(g.t2.iloc[0] if side == "end" else g.t1.iloc[0]))
    vals = [best.get((s, tr), (0.0, 0.0, 0, 99.0, -1, -1)) for s, tr in zip(F.side, F.track)]
    for j, nm in enumerate(PAIR_FEATS): F[nm] = [v[j] for v in vals]
    F["partner"] = [v[5] for v in vals]
    return F


def to_alarms(F, p):
    """Endpoints classified as an error -> alarms {kind, t0, t1, y, x, score, evidence}."""
    k = p.argmax(1); alarms = []
    for i, r in enumerate(F.itertuples(index=False)):
        if KINDS[k[i]] == "none": continue
        t0, t1 = (r.t, r.t + 1) if r.side == "end" else (r.t - 1, r.t)
        ev = {"track": int(r.track), r.side: int(r.t)}
        if KINDS[k[i]] == "break" and r.partner >= 0: ev["likely the same cell as track"] = int(r.partner)
        alarms.append(dict(kind=KINDS[k[i]], t0=int(t0), t1=int(t1), y=float(r.y), x=float(r.x), score=float(p[i, k[i]]),
                           evidence=ev, track=int(r.track), t=int(r.t)))
    return alarms


def detect(a):
    import lightgbm as lgb
    pairs = pair_scores(a.pairs_dir)
    if a.embed:   # principal directions of the centred vectors of the training wells' typical cells
        V = []
        for w in TRAIN:
            Z = np.load(a.dir / f"embed_{w}.npz"); V.append(Z["typical"] - Z["typical"].mean(0))
        V = np.concatenate(V); pca = np.linalg.svd(V / np.linalg.norm(V, axis=1, keepdims=True), full_matrices=False)[2].T
    data = {}
    for w in TRAIN + TEST:
        F = partner_feats(pd.read_parquet(a.dir / f"endpoints_{w}.parquet"), pairs[w])
        F["y_"] = F.kind.map(KINDS.index)
        F[["track", "side", "t", "partner"]].to_parquet(a.dir / f"partners_{w}.parquet")
        if a.embed:
            # every vector is taken relative to this well's typical cell (the mean of random masks), so what the
            # whole movie shares (modality, background) drops out
            Z = np.load(a.dir / f"embed_{w}.npz"); mu = Z["typical"].mean(0)
            cen = lambda v: (v - mu) / np.linalg.norm(v - mu, axis=1, keepdims=True)
            here = cen(Z["here"])
            cos = lambda v: np.where(np.isnan(v).any(1), np.nan, (here * cen(np.nan_to_num(v))).sum(1))
            F["cos_other"], F["cos_partner"], F["cos_neighbor"] = cos(Z["other"]), cos(Z["partner"]), cos(Z["neighbor"])
            dt = np.linalg.norm(Z["typical"] - mu, axis=1)
            F["typical_z"] = (np.linalg.norm(Z["here"] - mu, axis=1) - dt.mean()) / dt.std()   # how atypical a cell it looks
            F[[f"pc_here{i}" for i in range(N_PC)]] = here @ pca[:, :N_PC]
            dif = cen(Z["other"]) - here
            F[[f"pc_change{i}" for i in range(N_PC)]] = dif @ pca[:, :N_PC]
        data[w] = F
    feats = TRACK_FEATS + PAIR_FEATS + (EMBED_FEATS if a.embed else [])
    params = dict(objective="multiclass", num_class=len(KINDS), learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
                  feature_fraction=0.9, verbose=-1, num_threads=32)
    def train(ws):
        df = pd.concat([data[w] for w in ws])
        cnt = np.bincount(df.y_, minlength=len(KINDS)).astype(float)
        wt = (len(df) / (len(KINDS) * np.maximum(cnt, 1)))[df.y_]
        return lgb.train(params, lgb.Dataset(df[feats].astype(float), df.y_, weight=wt), num_boost_round=300)
    full = train(TRAIN)
    if not a.embed:
        full.save_model(str(a.dir / "endpoint_model.txt"))
    report = {}
    for w in TRAIN + TEST:
        m = train([x for x in TRAIN if x != w]) if w in TRAIN else full
        F = data[w]; p = m.predict(F[feats].astype(float)); k = p.argmax(1)
        alarms = to_alarms(F, p)
        (a.dir / f"alarms{'_embed' if a.embed else ''}_{w}.json").write_text(json.dumps(alarms))
        acc = float((k == F.y_.values).mean())
        report[w] = {"endpoints": len(F), "kind right": round(acc, 3), "alarms": len(alarms)}
        print(w, report[w])
    imp = full.feature_importance("gain")
    report["features"] = sorted(zip(feats, imp.round(1).tolist()), key=lambda x: -x[1])
    print(report["features"][:8])
    (a.dir / f"report{'_embed' if a.embed else ''}.json").write_text(json.dumps(report, indent=1))


def anchors(a):
    """The alarm queue of a well for harness.events (policy alarms.queue: anchors_endpoint10.json): one anchor per
    endpoint alarm, {t, id, yx, reasons: [kind], score, evidence}. Wells the detector was developed on take their
    out-of-fold alarms (alarms_<well>.json); any other well is scored by the saved models (endpoint_model.txt,
    <pairs-dir>/pair_model.txt, trained on the training wells) after its pairs and endpoint features are computed."""
    import lightgbm as lgb
    from break_detector import FEATS, pairs as make_pairs
    c = yaml.safe_load(open(a.card)); seq = c["paths"]["sequence"]; ws = ROOT / c["paths"]["workspace"]
    loo = a.dir / f"alarms_{seq}.json"
    if loo.exists():
        alarms = json.loads(loo.read_text())
        if alarms and "track" not in alarms[0]:   # written before alarms carried their endpoint
            F = pd.read_parquet(a.dir / f"endpoints_{seq}.parquet")
            key = {(round(r.y, 3), round(r.x, 3)): (int(r.track), int(r.t)) for r in F.itertuples(index=False)}
            for al in alarms:
                al["track"], al["t"] = key[(round(al["y"], 3), round(al["x"], 3))]
    else:
        make_pairs(argparse.Namespace(card=a.card, tax=None, out=a.pairs_dir))
        features(argparse.Namespace(card=a.card, dir=a.pairs_dir, out=a.dir))
        P = pd.read_parquet(a.pairs_dir / f"pairs_{seq}.parquet")
        P["p"] = lgb.Booster(model_file=str(a.pairs_dir / "pair_model.txt")).predict(P[FEATS].astype(float)) if len(P) else []
        F = partner_feats(pd.read_parquet(a.dir / f"endpoints_{seq}.parquet"), P)
        p = lgb.Booster(model_file=str(a.dir / "endpoint_model.txt")).predict(F[TRACK_FEATS + PAIR_FEATS].astype(float)) \
            if len(F) else np.zeros((0, len(KINDS)))   # e.g. round 2 of a tracking with no breaks left
        alarms = to_alarms(F, p)
    out = [dict(t=al["t"], id=al["track"], yx=[al["y"], al["x"]], reasons=[al["kind"]], score=round(al["score"], 4),
                evidence=al["evidence"]) for al in alarms]
    out.sort(key=lambda x: -x["score"])
    (ws / a.out).write_text(json.dumps(out))
    print(seq, len(out), "anchors ->", ws / a.out, "(out of fold)" if loo.exists() else "(saved models)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("features"); q.add_argument("--card", type=Path, required=True); q.add_argument("--dir", type=Path, required=True); q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("detect"); q.add_argument("--dir", type=Path, required=True); q.add_argument("--pairs-dir", type=Path, required=True); q.add_argument("--embed", action="store_true", help="add the image features of scripts/screen/endpoint_embed.py")
    q = sub.add_parser("anchors"); q.add_argument("--card", type=Path, required=True)
    q.add_argument("--dir", type=Path, default=ROOT / "work/screen/endpoint_detector10")
    q.add_argument("--pairs-dir", type=Path, default=ROOT / "work/screen/break_detector10")
    q.add_argument("--out", default="anchors_endpoint10.json")
    for q in sub.choices.values():   # which wells train the detector and which are only scored (default: the 13-well split, 10/3)
        q.add_argument("--train", nargs="+", default=None); q.add_argument("--test", nargs="+", default=None)
    a = p.parse_args()
    if a.train: TRAIN[:] = a.train
    if a.test: TEST[:] = a.test
    {"features": features, "detect": detect, "anchors": anchors}[a.cmd](a)
