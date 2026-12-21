"""Second round over a composed tracking (2026-11-07 rejoin study): the composed result of round 1 is screened again as if it
were the tracker's, and the places where an error pattern is left (an endpoint the screen alarms on) go back to the model.

  prep    make the composed tracking a sequence of its own, in work/rounds/<seq>/: data/ (links to the well's images, the
          composed masks and track list as <seq>_GT/{SEG,TRA}, and the reference), card.yaml (a copy of the well's card
          with these paths) and the workspace itself (screen queue, caches)
  new     the round-2 alarms that round 1 did not already have (same side, frame, and position within --tol px): those are
          the endpoints the composition made or moved; written as an alarm queue in the new workspace (--out name);
          --all keeps every round-2 alarm instead
  keep    after event selection on the full round-2 queue: keep the events that hold a new alarm (sample.json rewritten,
          the full one kept as sample_all.json), so a new endpoint is seen together with the alarms it pairs with

  python scripts/run/round2.py prep --card cards/complexeye/01_A3c.yaml --composed work/composed/01_A3c_x --seq 01_A3c_x_r2
  python scripts/run/round2.py new  --card <round-2 card> --round1 work/wells/01_A3c/anchors_endpoint10.json --queue anchors_endpoint10.json
  python scripts/run/round2.py keep --card <round-2 card> --events-dir work/runs/<seq>_events_<set>
"""
import argparse, json, os
from pathlib import Path
import numpy as np, yaml

ROOT = Path(__file__).resolve().parents[2]


def prep(a):
    c = yaml.safe_load(open(a.card)); p = c["paths"]
    src = ROOT / p["data"]
    ws = (Path(a.root).resolve() if a.root else ROOT / "work" / "rounds") / a.seq
    data = ws / "data"
    gt = data / f"{a.seq}_GT"
    gt.mkdir(parents=True, exist_ok=True)
    link = lambda at, to: at.exists() or at.is_symlink() or at.symlink_to(os.path.relpath(to, at.parent))
    images = p.get("images", p["sequence"])
    link(data / images, (src / images).resolve())
    if p.get("reference"):
        link(data / f"{p['reference']}_GT", (src / f"{p['reference']}_GT").resolve())
    for d in ("SEG", "TRA"):
        link(gt / d, Path(a.composed).resolve() / d)
    rel = lambda q: str(q.relative_to(ROOT)) if q.is_relative_to(ROOT) else str(q)   # card paths: relative to the root, or absolute
    c["name"] = f"{c['name']} -- round 2 over {Path(a.composed).name}"
    p.update(data=rel(data), images=images, sequence=a.seq, workspace=rel(ws), render_root=rel(ws / "render"))
    out = ws / "card.yaml"
    out.write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
    print("card ->", out)


def _side(x):
    return "end" if "end" in (x.get("evidence") or {}) else "start"


def new(a):
    c = yaml.safe_load(open(a.card)); ws = ROOT / c["paths"]["workspace"]
    r1 = json.loads(Path(a.round1).read_text()); r2 = json.loads((ws / a.queue).read_text())
    old = {}
    for x in r1:
        old.setdefault((_side(x), x["t"]), []).append(np.array(x["yx"]))
    def seen(x):
        return any(np.hypot(*(p - np.array(x["yx"]))) <= a.tol for p in old.get((_side(x), x["t"]), []))
    fresh = [x for x in r2 if a.all or not seen(x)]
    (ws / a.out).write_text(json.dumps(fresh))
    print(f"round 2: {len(r2)} alarms, {len(r2) - len([x for x in r2 if not seen(x)])} already in round 1 ({len(r1)}), "
          f"{len([x for x in r2 if not seen(x)])} new -> {ws / a.out}")


def keep(a):
    c = yaml.safe_load(open(a.card)); ws = ROOT / c["paths"]["workspace"]
    fresh = json.loads((ws / a.new_queue).read_text())
    d = Path(a.events_dir)
    sample = json.loads((d / "sample.json").read_text())
    if not (d / "sample_all.json").exists():
        (d / "sample_all.json").write_text(json.dumps(sample, indent=1))
    else:
        sample = json.loads((d / "sample_all.json").read_text())
    kept = [e for e in sample if any(int(x["id"]) in e["focus"] and e["frames"][0] <= x["t"] <= e["frames"][1] for x in fresh)]
    (d / "sample.json").write_text(json.dumps(kept, indent=1))
    print(f"{len(kept)} of {len(sample)} events hold a new alarm")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prep"); q.add_argument("--card", required=True); q.add_argument("--composed", required=True)
    q.add_argument("--seq", required=True)
    q.add_argument("--root", default=None, help="where the round's sequence goes (default: work/rounds)")
    q = sub.add_parser("new"); q.add_argument("--card", required=True); q.add_argument("--round1", required=True)
    q.add_argument("--queue", default="anchors_endpoint10.json"); q.add_argument("--out", default="anchors_new.json")
    q.add_argument("--tol", type=float, default=3.0); q.add_argument("--all", action="store_true")
    q = sub.add_parser("keep"); q.add_argument("--card", required=True); q.add_argument("--events-dir", required=True)
    q.add_argument("--new-queue", default="anchors_new.json")
    a = p.parse_args()
    {"prep": prep, "new": new, "keep": keep}[a.cmd](a)
