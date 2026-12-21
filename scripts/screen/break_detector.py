"""Break and miss detector: errors that show where a track ends or starts inside the image. A track that ends inside
the image and a track that starts nearby a few frames later may be one cell (a break: the tracker lost it for a few
frames and resumed it with a new id); a track end or start with no such partner is a cell lost for good or found
late (a miss). Only the tracking is used (track ends and starts, positions, areas), in the units of the card (cell
diameters d, the well's own p99 step), so nothing depends on the imaging modality. The detector reports; repairing
is the agent's job, and every break alarm names the two tracks as evidence.

  python scripts/screen/break_detector.py pairs --card cards/complexeye/<well>.yaml --tax work/taxonomy/<well>_tracker.json --out <dir>
  python scripts/screen/break_detector.py detect --dir <dir>          (leave-one-well-out; writes <dir>/alarms_<well>.json)

pairs: every interior track end with every track that starts 1..K+1 frames later within R d + p99 step x frames of
its last position; label: both ends are clean matches of the same reference cell (harness.eval.taxonomy).
detect: a LightGBM scores the pairs (training wells by the other training wells, test wells by all training wells);
pairs above 0.5, one-to-one best first, become break alarms; interior ends and starts left without one become miss
alarms. Alarms: {kind, t0, t1, y, x, score, evidence}, scored by scripts/screen/detector_eval.py.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, tifffile, yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
K, R = 10, 3.0
TRAIN = ["08_C4z", "04_G8z", "02_F2z", "08_D7c", "17_C8c", "03_F2c", "08_A7c", "08_H4c", "09_A1c", "02_F8c"]
TEST = ["01_A1c", "01_A2c", "01_A3c"]
FEATS = ["gap", "dist_d", "dist_step", "log_area", "n_cand_end", "n_cand_start", "rank_end", "rank_start",
         "margin_end", "len_end", "len_start", "border_end", "border_start"]


def tracks_of(seg_dir):
    tr = {}
    for line in (seg_dir.parent / "TRA" / "man_track.txt").read_text().split("\n"):
        if line.strip():
            i, s, e, p = map(int, line.split()); tr[i] = (s, e, p)
    return tr


def pairs(a):
    from harness import config as cfg
    from harness.eval.taxonomy import _objects
    cfg.use(a.card, ROOT / "policies/default.yaml"); card = cfg.card()
    c = yaml.safe_load(open(a.card)); d = float(c["measured"]["diameter_px"]); step = float(c["measured"]["step_px"]["p99"])
    seq = c["paths"]["sequence"]
    seg_dir = card.gt() / "SEG"; tr = tracks_of(seg_dir)
    n = len(list(seg_dir.glob("man_seg*.tif")))
    need = {}
    for i, (s, e, _) in tr.items():
        need.setdefault(s, set()).add(i); need.setdefault(e, set()).add(i)
    obj = {}
    for f, ids in need.items():
        o = _objects(tifffile.imread(seg_dir / f"man_seg{f:03d}.tif"))
        for i in ids:
            if i in o: obj[(f, i)] = o[i]
    H, W = tifffile.imread(seg_dir / "man_seg000.tif").shape
    border = lambda o: min(o[0], o[1], H - o[0], W - o[1]) / d
    ends = [(i, e, obj[(e, i)]) for i, (s, e, _) in tr.items() if e < n - 1 and (e, i) in obj and border(obj[(e, i)]) > 1]
    starts = [(i, s, obj[(s, i)]) for i, (s, e, _) in tr.items() if s > 0 and (s, i) in obj and border(obj[(s, i)]) > 1]
    rows = []
    for t1, fe, o1 in ends:
        for t2, fs, o2 in starts:
            dt = fs - fe
            if not 1 <= dt <= K + 1 or t2 == t1:
                continue
            dist = np.hypot(o1[0] - o2[0], o1[1] - o2[1])
            if dist > R * d + step * dt:
                continue
            rows.append(dict(t1=t1, t2=t2, fe=fe, fs=fs, ye=o1[0], xe=o1[1], ys=o2[0], xs=o2[1], gap=dt - 1,
                             dist_d=dist / d, dist_step=dist / (step * dt), log_area=np.log(o2[2] / o1[2]),
                             len_end=(tr[t1][1] - tr[t1][0] + 1) / n, len_start=(tr[t2][1] - tr[t2][0] + 1) / n,
                             border_end=border(o1), border_start=border(o2)))
    P = pd.DataFrame(rows)
    if len(P):
        P["n_cand_end"] = P.groupby("t1").t2.transform("count"); P["n_cand_start"] = P.groupby("t2").t1.transform("count")
        P["rank_end"] = P.groupby("t1").dist_d.rank(method="first"); P["rank_start"] = P.groupby("t2").dist_d.rank(method="first")
        best = P.groupby("t1").dist_d.transform("min")
        second = P.groupby("t1").dist_d.transform(lambda x: np.sort(x.values)[1] if len(x) > 1 else 99.0)
        P["margin_end"] = np.where(P.dist_d == best, second - best, best - P.dist_d)
    ref_at = {}   # (frame, tracker id) -> reference cell; without a taxonomy result (a new well) no labels
    if a.tax:
        tax = json.loads(a.tax.read_text())
        ref_at = {(f, t): int(r) for r, obs in tax["clean"].items() for f, t in obs}
    P["label"] = [ref_at.get((fe, t1), -1) == ref_at.get((fs, t2), -2) for t1, t2, fe, fs in zip(P.t1, P.t2, P.fe, P.fs)] if len(P) else []
    a.out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(a.out / f"pairs_{seq}.parquet")
    pd.DataFrame([(i, f, o[0], o[1], "end") for i, f, o in ends] + [(i, f, o[0], o[1], "start") for i, f, o in starts],
                 columns=["track", "t", "y", "x", "side"]).to_parquet(a.out / f"ends_{seq}.parquet")
    print(seq, f"{len(ends)} interior ends, {len(starts)} interior starts, {len(P)} pairs, {int(P.label.sum()) if len(P) else 0} same-cell")


def detect(a):
    import lightgbm as lgb
    data = {w: pd.read_parquet(a.dir / f"pairs_{w}.parquet") for w in TRAIN + TEST}
    params = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, verbose=-1, num_threads=16)
    def train(ws):
        df = pd.concat([data[w] for w in ws])
        return lgb.train(params, lgb.Dataset(df[FEATS].astype(float), df.label.astype(int)), num_boost_round=200)
    models = {w: train([x for x in TRAIN if x != w]) for w in TRAIN}; full = train(TRAIN)
    for w in TRAIN + TEST:
        P = data[w].reset_index(drop=True); E = pd.read_parquet(a.dir / f"ends_{w}.parquet")
        sc = models.get(w, full).predict(P[FEATS].astype(float)) if len(P) else np.zeros(0)
        alarms, used1, used2 = [], set(), set()
        for k in np.argsort(-sc):
            if sc[k] < 0.5: break
            r = P.iloc[k]; t1, t2 = int(r.t1), int(r.t2)
            if t1 in used1 or t2 in used2: continue
            used1.add(t1); used2.add(t2)
            alarms.append(dict(kind="break", t0=int(r.fe), t1=int(r.fs), y=float((r["ye"] + r["ys"]) / 2), x=float((r["xe"] + r["xs"]) / 2),
                               score=float(sc[k]), evidence=dict(ends=t1, at=int(r.fe), starts=t2, from_=int(r.fs), gap=int(r.gap))))
        best = {}
        for k, t1 in enumerate(P.t1): best[("end", int(t1))] = max(best.get(("end", int(t1)), 0), sc[k])
        for k, t2 in enumerate(P.t2): best[("start", int(t2))] = max(best.get(("start", int(t2)), 0), sc[k])
        for tr, f, y, x, side in E.itertuples(index=False):
            if (side == "end" and tr in used1) or (side == "start" and tr in used2): continue
            alarms.append(dict(kind="miss", t0=int(f) if side == "end" else int(f) - 1, t1=int(f) + 1 if side == "end" else int(f),
                               y=float(y), x=float(x), score=float(1 - best.get((side, int(tr)), 0)),
                               evidence={"track": int(tr), side: int(f), "partner score": float(best.get((side, int(tr)), 0))}))
        (a.dir / f"alarms_{w}.json").write_text(json.dumps(alarms))
        print(w, sum(x["kind"] == "break" for x in alarms), "break alarms,", sum(x["kind"] == "miss" for x in alarms), "miss alarms")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("pairs"); q.add_argument("--card", type=Path, required=True); q.add_argument("--tax", type=Path, default=None, help="taxonomy result: labels (training only)"); q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("detect"); q.add_argument("--dir", type=Path, required=True)
    for q in sub.choices.values():   # which wells train the detector and which are only scored (default: the 13-well split, 10/3)
        q.add_argument("--train", nargs="+", default=None); q.add_argument("--test", nargs="+", default=None)
    a = p.parse_args()
    if a.train: TRAIN[:] = a.train
    if a.test: TEST[:] = a.test
    {"pairs": pairs, "detect": detect}[a.cmd](a)
