"""Summary of value-of-information probes (agentic_voi.py): which turns and tools moved the student's decision.

Per trajectory, curve c[b] = share of right forced decisions after the first b turns; turn j's value is c[j+1] - c[j],
shared by the calls of that turn. Reported per run: how often a turn helped (> 0), did nothing (= 0) or hurt (< 0), per
tool; how many turns the teacher spent before its first edit (J) against the first sufficient boundary b* (the first b
with c[b] >= theta and within slack of the best); and the same by error kind.

  python scripts/run/agentic_voi_report.py --voi work/agentic/voi1 [--theta 0.5 --slack 0.25]
"""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

EV = ("zoom_in", "inspect_frames", "inspect_motion", "inspect_lineage", "find_candidates", "run_sam")


def sufficient(curve, theta, slack):
    best = max(curve) if curve else 0
    for b, s in enumerate(curve):
        if s >= theta and s >= best - slack:
            return b
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voi", type=Path, required=True)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--slack", type=float, default=0.25)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    report = {}
    for run in sorted(p for p in a.voi.iterdir() if p.is_dir()):
        vs = [json.loads(p.read_text()) for p in sorted(run.glob("*/voi.json"))]
        if not vs:
            continue
        tool = defaultdict(Counter)
        turns = Counter()
        kinds = defaultdict(list)
        js, bs, never, at0 = [], [], 0, 0
        gain_by_turn = []
        for v in vs:
            c = v["curve"]
            J = v["first_edit_turn"]
            b = sufficient(c, a.theta, a.slack)
            js.append(J)
            if b is None:
                never += 1
            else:
                bs.append(b)
                at0 += b == 0
            kinds[v["kind"]].append((J, b, c[0] if c else 0, max(c) if c else 0))
            for j, calls in enumerate(v["turn_calls"]):
                if j + 1 >= len(c):
                    break
                d = c[j + 1] - c[j]
                sign = "helped" if d > 0.01 else "hurt" if d < -0.01 else "no effect"
                turns[sign] += 1
                gain_by_turn.append(d)
                for name in calls:
                    if name in EV:
                        tool[name][sign] += 1
                        tool[name]["calls"] += 1
                        tool[name]["gain"] += d
        n = len(vs)
        print(f"\n== {run.name}: {n} trajectories")
        print(f"   student decides right before any evidence (b*=0): {at0}; needs some evidence: {len(bs) - at0}; "
              f"never reaches theta: {never}")
        if bs:
            pairs = [(v["first_edit_turn"], sufficient(v["curve"], a.theta, a.slack)) for v in vs]
            pairs = [(J, b) for J, b in pairs if b is not None]
            print(f"   turns before the teacher's first edit: mean {sum(js) / n:.1f}; first sufficient boundary b*: mean "
                  f"{sum(bs) / len(bs):.1f}; turns after b* (no gain for the student) in trajectories that reach it: "
                  f"{sum(J - b for J, b in pairs)} of {sum(J for J, _ in pairs)}")
        tt = sum(turns.values()) or 1
        print(f"   turns: helped {turns['helped']} ({100 * turns['helped'] / tt:.0f}%), no effect {turns['no effect']} "
              f"({100 * turns['no effect'] / tt:.0f}%), hurt {turns['hurt']} ({100 * turns['hurt'] / tt:.0f}%)")
        for name, t in sorted(tool.items(), key=lambda kv: -kv[1]["calls"]):
            m = t["calls"] or 1
            print(f"   {name:16s} {t['calls']:4d} calls in turns that helped {100 * t['helped'] / m:3.0f}%, no effect "
                  f"{100 * t['no effect'] / m:3.0f}%, hurt {100 * t['hurt'] / m:3.0f}%; mean change {t['gain'] / m:+.3f}")
        for k, rows in sorted(kinds.items()):
            bb = [b for _, b, _, _ in rows if b is not None]
            print(f"   {k:11s} n {len(rows):2d}: c[0] mean {sum(r[2] for r in rows) / len(rows):.2f}, best mean "
                  f"{sum(r[3] for r in rows) / len(rows):.2f}, b* mean {sum(bb) / len(bb) if bb else float('nan'):.1f} "
                  f"(reached {len(bb)}), teacher's J mean {sum(r[0] for r in rows) / len(rows):.1f}")
        report[run.name] = {"n": n, "tool": {k: dict(v) for k, v in tool.items()}, "turns": dict(turns),
                            "b_star": bs, "J": js, "never": never}
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
