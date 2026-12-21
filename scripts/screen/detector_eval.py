"""Score an error detector's alarms against the errors by cause (harness.eval.taxonomy), per error event.

  python scripts/screen/detector_eval.py --wells 01_A1c 01_A2c --alarms 'work/screen/endpoint_detector10/alarms_{well}.json'

Alarms: a JSON list of {kind, t0, t1, y, x, score, evidence}. Errors: work/screen/error_points/<well>.parquet
(scripts/screen/error_points.py: every error's position per frame, numbered by ev). An alarm hits an error when the
error has a position in frames t0-1..t1+1 within R_D cell diameters of the alarm. Reports per kind of error: how many
were hit by any alarm, and by an alarm of the same kind; per kind of alarm: how many hit an error, and one of the same
kind.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[2]
R_D = 1.5
KINDS = ["merge", "split", "miss", "artifact", "break", "wrong link", "false division", "missed division"]


def score(well, alarms):
    d = float(yaml.safe_load(open(ROOT / f"cards/complexeye/{well}.yaml"))["measured"]["diameter_px"])
    P = pd.read_parquet(ROOT / f"work/screen/error_points/{well}.parquet")
    kind_of = P.groupby("ev").kind.first().to_dict()
    by_t = {t: g for t, g in P.groupby("t")}
    hit_any, hit_same = set(), set()
    a_hit, a_same = [], []
    for a in alarms:
        evs = set()
        for t in range(a["t0"] - 1, a["t1"] + 2):
            g = by_t.get(t)
            if g is not None:
                close = np.hypot(g.y.values - a["y"], g.x.values - a["x"]) <= R_D * d
                evs |= set(g.ev.values[close].tolist())
        same = {e for e in evs if kind_of[e] == a["kind"]}
        hit_any |= evs; hit_same |= same
        a_hit.append(bool(evs)); a_same.append(bool(same))
    errors = {k: {"events": 0, "found": 0, "found as this kind": 0} for k in KINDS}
    for e, k in kind_of.items():
        errors[k]["events"] += 1; errors[k]["found"] += e in hit_any; errors[k]["found as this kind"] += e in hit_same
    alarm = defaultdict(lambda: {"alarms": 0, "on an error": 0, "on an error of this kind": 0})
    for a, h, s in zip(alarms, a_hit, a_same):
        alarm[a["kind"]]["alarms"] += 1; alarm[a["kind"]]["on an error"] += h; alarm[a["kind"]]["on an error of this kind"] += s
    return {"errors": {k: v for k, v in errors.items() if v["events"]}, "alarms": dict(alarm)}


def add(acc, r):
    for part in ("errors", "alarms"):
        for k, v in r[part].items():
            for kk, vv in v.items():
                acc[part].setdefault(k, defaultdict(int))[kk] += vv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wells", nargs="+", required=True)
    p.add_argument("--alarms", required=True, help="path with {well}")
    p.add_argument("--groups", nargs="*", default=[], help="name=well,well ... pooled rows")
    a = p.parse_args()
    res = {w: score(w, json.loads(Path(a.alarms.format(well=w)).read_text())) for w in a.wells}
    groups = dict(g.split("=") for g in a.groups) or {"all": ",".join(a.wells)}
    out = {}
    for name, ws in groups.items():
        acc = {"errors": {}, "alarms": {}}
        for w in ws.split(","): add(acc, res[w])
        out[name] = acc
        print(f"== {name}")
        for k, v in acc["errors"].items():
            print(f"  error {k:15s} {v['events']:5d}  found {v['found'] / v['events']:5.0%}  as this kind {v['found as this kind'] / v['events']:5.0%}")
        for k, v in acc["alarms"].items():
            print(f"  alarm {k:15s} {v['alarms']:5d}  on an error {v['on an error'] / v['alarms']:5.0%}  of this kind {v['on an error of this kind'] / v['alarms']:5.0%}")
    print(json.dumps({"per well": res, **out}, default=dict)[:0])


if __name__ == "__main__":
    main()
