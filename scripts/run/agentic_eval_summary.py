"""Side-by-side summary of runs on one case set (2026-11-25): per run, the targets removed (all, and without a new
error) by error kind, the false alarms left alone, the whole field's fixed and new errors, and the cost: evidence calls,
output tokens and seconds per episode. Only cases every listed run finished are compared.

  python scripts/run/agentic_eval_summary.py --dir work/agentic/eval2 --runs base_v1 base_v2 sft1_27b ...

The targets are those of the folder's cases.json, not those an episode was run with (2026-11-26: the test cases were
relabelled, a merge is also a target of the events on the swallowed cell's track; the cases before that are in
cases_before_merge_owners.json). A target the episode was run with is judged by its stored `left`, a merge target
added since by the episode's fixed events (agentic_cases._merge_gone), so older runs need no rerun.
"""
import argparse, json, statistics as st, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KINDS = ["break", "wrong link", "miss", "artifact", "merge", "split", "mixed"]
_found = {}


def targets_gone(case, t):
    """Whether the episode t removed every target of `case` (the case as cases.json has it now)."""
    sc = t["score"]
    key = lambda tg: json.dumps(tg.get("key", tg.get("ref"))) + str(tg["first"] if "first" in tg else tg.get("f1"))
    old = {key(tg): x["left"] for tg, x in zip(t["case"]["targets"], sc["targets"])}
    for tg in case["targets"]:
        if key(tg) in old:
            if old[key(tg)]:
                return False
        elif tg["kind"] == "merge":
            from scripts.run.agentic_cases import _merge_gone, base_of
            w = case["well"]
            if w not in _found:
                _found[w] = {x[0]: x for x in base_of(w)[0]}
            if not _merge_gone(tg, sc["fixed"], _found[w]):
                return False
        else:
            raise SystemExit(f"{case['id']}: a target the episode was not run with and that is not a merge")
    return True

EV = ("zoom_in", "inspect_frames", "inspect_motion", "inspect_lineage", "find_candidates", "run_sam")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cases = {c["id"]: c for c in json.loads((a.dir / "cases.json").read_text())}
    T = {}
    for r in a.runs:
        T[r] = {}
        for p in (a.dir / r).glob("*/trajectory.json"):
            t = json.loads(p.read_text())
            if t["status"] != "api_error" and t.get("score"):
                T[r][p.parent.name] = t
    common = [c for c in cases if all(c in T[r] for r in a.runs)]
    print(f"{len(common)} cases finished by every run ({Counter(cases[c]['kind'] for c in common)})")
    fx = lambda t: targets_gone(cases[t["case"]["id"]], t)
    rows = []
    head = f"{'run':22s} {'targets':>8s} {'clean':>6s} " + " ".join(f"{k[:6]:>7s}" for k in KINDS) + \
           f" {'alarms ok':>9s} {'fixed':>6s} {'new':>5s} {'net':>5s} {'calls':>6s} {'in tok':>7s} {'out tok':>8s} {'sec':>5s}"
    print(head)
    for r in a.runs:
        ts = [T[r][c] for c in common]
        kind = lambda t: cases[t["case"]["id"]]["kind"]
        tg = [t for t in ts if cases[t["case"]["id"]]["targets"]]
        ctl = [t for t in ts if not cases[t["case"]["id"]]["targets"]]
        by = {k: (sum(1 for t in tg if kind(t) == k and fx(t)), sum(1 for t in tg if kind(t) == k)) for k in KINDS}
        fixed = sum(len(t["score"]["fixed"]) for t in ts)
        new = sum(len(t["score"]["introduced"]) for t in ts)
        calls = [sum(1 for l in t.get("tool_log", []) if l["name"] in EV) for t in ts]
        row = {"run": r, "targets": sum(map(fx, tg)), "of": len(tg), "clean": sum(1 for t in tg if fx(t) and not t["score"]["introduced"]),
               "by_kind": by, "alarms_ok": sum(1 for t in ctl if not t["score"]["introduced"]), "controls": len(ctl),
               "fixed": fixed, "new": new, "calls_mean": st.mean(calls), "calls_median": st.median(calls),
               "in_tokens_median": st.median(t["usage"]["in"] for t in ts),
               "out_tokens_median": st.median(t["usage"]["out"] for t in ts), "seconds_median": st.median(t["seconds"] for t in ts)}
        rows.append(row)
        print(f"{r:22s} {row['targets']:3d}/{row['of']:<4d} {row['clean']:6d} " + " ".join(f"{by[k][0]:3d}/{by[k][1]:<3d}" for k in KINDS) +
              f" {row['alarms_ok']:4d}/{row['controls']:<4d} {fixed:6d} {new:5d} {fixed - new:+5d} {row['calls_mean']:6.1f} "
              f"{row['in_tokens_median']:7.0f} {row['out_tokens_median']:8.0f} {row['seconds_median']:5.0f}")
    if a.out:
        a.out.write_text(json.dumps({"common": common, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
