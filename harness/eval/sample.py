"""Drawing events to run (L3: the draw is stratified by whether the reference changed the window). A card without a
reference (a new movie) samples every event that is not too long, as group "unscored"."""
import json, random
import numpy as np

from .. import config as cfg
from ..events import make_events, max_len
from .reference import ref_pairs, sites_between



def select(a):
    events = make_events(a.rule)
    MAX = max_len(a.rule)
    long_ = [e for e in events if e["frames"][1] - e["frames"][0] + 1 > MAX]
    short = [e for e in events if e not in long_]
    rng = random.Random(20261025)
    rng.shuffle(short)
    if cfg.card().reference is None:   # nothing to count differences against: ask every event
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "events.json").write_text(json.dumps(events))
        (a.out / "sample.json").write_text(json.dumps([dict(e, group="unscored") for e in short], indent=1))
        print(f"{len(events)} events ({len(long_)} longer than {MAX} frames, not sampled); sampled {len(short)} (no reference)")
        return
    control, changed = [], []
    for e in short:  # count reference differences only until the sample is full
        if len(control) >= a.n_control and len(changed) >= a.n_changed:
            break
        sites = sites_between(ref_pairs(range(e["frames"][0], e["frames"][1] + 1), e["crop"]))
        e["ref_sites"] = len(sites)
        if not sites and len(control) < a.n_control:
            control.append(e)
        elif sites and len(changed) < a.n_changed:
            changed.append(e)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "events.json").write_text(json.dumps(events))
    (a.out / "sample.json").write_text(json.dumps([dict(e, group="control") for e in control] + [dict(e, group="changed") for e in changed], indent=1))
    print(f"{len(events)} events ({len(long_)} longer than {MAX} frames, not sampled); sampled {len(control)} without and "
          f"{len(changed)} with reference differences")


def reselect(a):
    """The events of another sample, re-windowed with this rule: for each old event, the new event that
    shares a flagged track with it and overlaps it most in time."""
    events = make_events(a.rule)
    old = json.loads((a.src / "sample.json").read_text())
    picked = {}
    for o in old:
        def overlap(e):
            return min(o["frames"][1], e["frames"][1]) - max(o["frames"][0], e["frames"][0]) + 1
        cand = [e for e in events if set(e["focus"]) & set(o["focus"]) and overlap(e) > 0]
        e = max(cand, key=overlap)
        if e["id"] in picked:
            continue
        sites = sites_between(ref_pairs(range(e["frames"][0], e["frames"][1] + 1), e["crop"]))
        picked[e["id"]] = dict(e, ref_sites=len(sites), group="changed" if sites else "control", was=o["id"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "events.json").write_text(json.dumps(events))
    (a.out / "sample.json").write_text(json.dumps(list(picked.values()), indent=1))
    lens = np.array([e["frames"][1] - e["frames"][0] + 1 for e in events])
    print(f"{len(events)} events (length median {int(np.median(lens))}, p90 {int(np.percentile(lens, 90))}, max {lens.max()}); "
          f"{len(picked)} cover the {len(old)} old ones")
    for e in picked.values():
        o = next(x for x in old if x["id"] == e["was"])
        print(f"  {e['was']:14s} t{o['frames'][0]}-{o['frames'][1]} {o['focus']} -> {e['id']:14s} t{e['frames'][0]}-{e['frames'][1]} "
              f"focus {e['focus']} ({e['group']}, {e['ref_sites']} ref diffs)")
