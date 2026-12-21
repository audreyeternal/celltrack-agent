"""A scripted episode of the agentic harness: the turns come from a plan file instead of a model (2026-11-26).

For the training cases no teacher repairs cleanly, the trajectory is written by hand (by Claude, from the pictures and
the reference's answer) and played through the same loop, tools and scoring as a model's episode, so that the saved
trajectory.json has the same form and its edits are checked against the reference like any other.

  answer  what the reference says about a case: per reference cell of the window, the tracker masks matched to it
          in each frame (- none, a+b pieces, a* a mask shared with another cell), the positions where it has no clean
          match, and tracker masks on no cell. With --plan: the same after the plan's edits.
  play    run a plan and save the trajectory in <out>/<case id>/ (overwrites a trajectory that has not finished, or
          any with --force); prints each call's result and picture files from turn --show on, then the score.

A plan is a JSON list of turns: [{"say": "one sentence", "calls": [{"name": "inspect_frames", "args": {...}}, ...]}].
A plan without a finish call stops with status api_error ("plan ended"), which is how a plan is built up step by step.

  python scripts/run/agentic_script.py answer --cases work/agentic/train1/cases.json --case 02_F8c_ev_t044_113
  python scripts/run/agentic_script.py play --cases work/agentic/train1/cases.json --case 02_F8c_ev_t044_113 \
      --plan work/agentic/train1/scripted_v2/plans/02_F8c_ev_t044_113.json --out work/agentic/train1/scripted_v2
"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace as NS
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.agentic import loop, score as S
from harness.agentic.state import State
from harness.agentic.tools import Env
from scripts.run import agentic_probe as P


class Scripted:
    """Stands in for the OpenAI client: answers turn k with the plan's turn k."""
    def __init__(self, plan):
        self.plan, self.k = plan, 0
        self.chat = self.completions = self

    def create(self, **req):
        if self.k >= len(self.plan):
            raise RuntimeError("plan ended")
        t = self.plan[self.k]
        self.k += 1
        tcs = [NS(id=f"call_{self.k}_{j}", function=NS(name=c["name"], arguments=json.dumps(c.get("args") or {})))
               for j, c in enumerate(t.get("calls") or [])]
        m = NS(content=t.get("say") or "", tool_calls=tcs, model_extra={}, reasoning_content=None)
        return NS(usage=None, choices=[NS(message=m, finish_reason="tool_calls")], model_extra={}, service_tier=None)


def table(found, case, pad_f=4, pad_px=25, base=None):
    """The reference's cells in the case's window against the tracking `found` describes."""
    y0, x0, y1, x1 = case["crop"]
    f0, f1 = max(0, case["frames"][0] - pad_f), min(len(found) - 1, case["frames"][1] + pad_f)
    by_f = {x[0]: x for x in found}
    inside = lambda o: x0 - pad_px <= o[1] <= x1 + pad_px and y0 - pad_px <= o[0] <= y1 + pad_px
    refs = sorted({r for f in range(f0, f1 + 1) for r, o in by_f[f][3].items() if inside(o)})
    focus = set(case["focus"])
    near = lambda r: any(set(by_f[f][5].get(r, [])) & focus for f in range(f0, f1 + 1))
    lines = [f"frames {f0}-{f1}, region x {x0}-{x1}, y {y0}-{y1}; flagged tracks {sorted(focus)}"]
    odd = []
    for r in refs:
        cells, bad, seq = [], [], []
        for f in range(f0, f1 + 1):
            _, _, ot, orf, t_of, r_of = by_f[f]
            if r not in orf:
                cells.append(".")
                continue
            ts = r_of.get(r, [])
            if not ts:
                cells.append("-"); bad.append((f, "no mask", orf[r]))
            elif len(ts) >= 2:
                cells.append("+".join(str(t) for t in ts)); bad.append((f, "pieces " + "+".join(str(t) for t in ts), orf[r]))
            elif len(t_of[ts[0]]) >= 2:
                cells.append(f"{ts[0]}*"); bad.append((f, f"mask {ts[0]} shared with cells {[q for q in t_of[ts[0]] if q != r]}", orf[r]))
            else:
                cells.append(str(ts[0])); seq.append(ts[0])
        changes = len({t for t in seq}) > 1
        if not bad and not changes and not near(r):
            continue                                   # a cell the tracker follows without trouble and no flagged track
        lines.append(f"cell {r}: " + " ".join(cells))
        for f, what, o in bad:
            odd.append(f"  cell {r} frame {f}: {what}; the cell is at ({o[1]:.0f},{o[0]:.0f})")
    lines.append("(one column per frame; . the reference has no such cell in that frame)")
    lines += odd
    for f in range(f0, f1 + 1):
        _, _, ot, orf, t_of, r_of = by_f[f]
        for t, rs in t_of.items():
            if not rs and t in ot and inside(ot[t]):
                lines.append(f"  frame {f}: mask {t} at ({ot[t][1]:.0f},{ot[t][0]:.0f}) lies on no reference cell")
    return "\n".join(lines)


def case_of(a):
    cases = json.loads(a.cases.read_text())
    return next(c for c in cases if c["id"] == a.case)


def answer(a):
    case = case_of(a)
    card = P.card_of(case["well"])
    found, res = P.base_of(case["well"])
    print(f"{case['id']} [{case['kind']}]; the screen's guess {case.get('screen_kinds')}")
    for t in case["targets"]:
        print("  target:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in t.items()})
    y0, x0, y1, x1 = case["crop"]
    f0, f1 = case["frames"]
    for e in P.errors_of(case["well"]):
        if e["first"] <= f1 + 4 and e["last"] >= f0 - 4 and x0 - 25 <= e["x"] <= x1 + 25 and y0 - 25 <= e["y"] <= y1 + 25 and e not in case["targets"]:
            print("  other error near:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in e.items()})
    print(table(found, case, a.pad_frames, a.pad_px))


def fromtraj(a):
    """A recorded episode as a plan (failed calls and the finish left out), to be edited and played again."""
    t = json.loads(a.traj.read_text())
    plan = []
    for tr in t["turns"]:
        calls = []
        for c in tr["calls"]:
            if "| error]" in c["result"].split("\n")[0] or (c["name"] == "finish" and not a.keep_finish):
                continue
            args = c["arguments"]
            calls.append({"name": c["name"], "args": json.loads(args) if isinstance(args, str) else args})
        if calls:
            plan.append({"say": tr.get("content") or "", "calls": calls})
    a.plan.parent.mkdir(parents=True, exist_ok=True)
    a.plan.write_text(json.dumps(plan, indent=1))
    print(f"{len(plan)} turns -> {a.plan}")


def _memo_sam():
    """SAM2 answers kept in memory, so that variants of one plan do not ask the service again."""
    from harness.agentic import sam
    if getattr(sam.request, "_memo", None) is not None:
        return
    orig, memo = sam.request, {}

    def request(*args, **kw):
        k = json.dumps([str(x) for x in args] + sorted((a, str(b)) for a, b in kw.items()))
        if k not in memo:
            memo[k] = orig(*args, **kw)
        return memo[k]
    request._memo = memo
    sam.request = request


def _quiet_play(case, plan, out, max_calls=24):
    import contextlib, io, shutil
    found, res = P.base_of(case["well"])
    d = out / case["id"]
    shutil.rmtree(d, ignore_errors=True)
    args = NS(out=out, mode="agent", max_calls=max_calls, harness=2, inline=False, no_prefetch=False, seed=None,
              model="scripted", max_tokens=0, temperature=None, max_turns=60, max_cost=0)
    with contextlib.redirect_stdout(io.StringIO()):
        return P.episode(case, args, Scripted(plan), None, [0.0])


def prune(a):
    """Variants of a plan with some of its edits left out: which ones remove every target without a new error.
    Tried: each edit alone left out, then every edit that names one track left out (per track)."""
    import tempfile
    _memo_sam()
    case = case_of(a)
    plan = json.loads(a.plan.read_text())
    slots = [(i, j, k) for i, t in enumerate(plan) for j, c in enumerate(t["calls"]) if c["name"] == "apply_edit"
             for k in range(len(c["args"]["edits"]))]
    def edit(s):
        i, j, k = s
        return plan[i]["calls"][j]["args"]["edits"][k]
    def tracks(e):
        out = set()
        for key in ("source_track", "target_track", "track_id", "track_a", "track_b"):
            if e.get(key) is not None:
                out.add(int(e[key]))
        out |= {int(v) for v in e.get("track_ids") or []}
        return out
    tmp = Path(tempfile.mkdtemp(dir=a.out))
    def run(drop):
        p = json.loads(json.dumps(plan))
        for i, j, k in sorted(drop, reverse=True):
            del p[i]["calls"][j]["args"]["edits"][k]
        for t in p:       # an apply_edit left without edits goes, and a turn left without calls
            t["calls"] = [c for c in t["calls"] if c["name"] != "apply_edit" or c["args"]["edits"]]
        p = [t for t in p if t["calls"]]
        tr = _quiet_play(case, p, tmp)
        sc = tr.get("score") or {}
        ok = tr["status"] == "finished" and sc and all(x["left"] == 0 for x in sc["targets"]) and not sc["introduced"]
        return ok, sc, tr
    ok, sc, _ = run([])
    print(f"as recorded: clean {ok}; targets {sc.get('targets')}; fixed {len(sc.get('fixed') or [])}; new {sc.get('introduced')}")
    groups = [([s], f"edit {n}: {json.dumps(edit(s))[:150]}") for n, s in enumerate(slots)]
    for tid in sorted({t for s in slots for t in tracks(edit(s))}):
        g = [s for s in slots if tid in tracks(edit(s))]
        if 1 < len(g) < len(slots):
            groups.append((g, f"every edit naming track {tid} ({len(g)})"))
    for g, label in groups:
        ok, sc, _ = run(g)
        if ok or a.verbose:
            print(f"{'CLEAN' if ok else '     '} without {label}: fixed {len(sc.get('fixed') or [])}, new {[(e[0], e[1], e[2]) for e in sc.get('introduced') or []]}")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def play(a):
    case = case_of(a)
    plan = json.loads(a.plan.read_text())
    d = a.out / case["id"]
    if a.force and (d / "trajectory.json").exists():
        (d / "trajectory.json").unlink()
    found, res = P.base_of(case["well"])
    args = NS(out=a.out, mode="agent", max_calls=a.max_calls, harness=2, inline=False, no_prefetch=False, seed=None,
              model="scripted", max_tokens=0, temperature=None, max_turns=60, max_cost=0)
    a.out.mkdir(parents=True, exist_ok=True)
    state_box = {}
    orig = P.State
    P.State = lambda card: state_box.setdefault("s", orig(card))       # keep the episode's state for the table below
    try:
        traj = P.episode(case, args, Scripted(plan), None, [0.0])
    finally:
        P.State = orig
    for j, tr in enumerate(traj["turns"]):
        if j < a.show:
            continue
        print(f"--- turn {j}: {tr['content']}")
        for c in tr["calls"]:
            print(f"CALL {c['name']} {c['arguments']}")
            print(c["result"] if a.full else c["result"][:a.chars])
            for p in c["images"]:
                print("  picture:", p)
    sc = traj.get("score") or {}
    print(f"\nstatus {traj['status']} {traj.get('error', '')}; calls {traj['calls']}; errors {sc.get('total_before')} -> {sc.get('total_after')}")
    print("targets:", sc.get("targets"))
    print("fixed:", sc.get("fixed"))
    print("introduced:", sc.get("introduced"))
    if "s" in state_box and state_box["s"].changed_frames():
        print("\nafter the edits:\n" + table(S.after_findings(state_box["s"], found), case, a.pad_frames, a.pad_px))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("answer", "play"):
        p = sub.add_parser(name)
        p.add_argument("--cases", type=Path, required=True); p.add_argument("--case", required=True)
        p.add_argument("--pad-frames", type=int, default=4); p.add_argument("--pad-px", type=int, default=25)
    p.add_argument("--plan", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-calls", type=int, default=24); p.add_argument("--show", type=int, default=0)
    p.add_argument("--chars", type=int, default=1200); p.add_argument("--full", action="store_true"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("prune")
    p.add_argument("--cases", type=Path, required=True); p.add_argument("--case", required=True)
    p.add_argument("--plan", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verbose", action="store_true")
    p = sub.add_parser("fromtraj")
    p.add_argument("--traj", type=Path, required=True); p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--keep-finish", action="store_true")
    a = ap.parse_args()
    {"answer": answer, "play": play, "fromtraj": fromtraj, "prune": prune}[a.cmd](a)
