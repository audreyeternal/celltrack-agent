"""Probe of the agentic harness (harness.agentic) on single cases: a few events of the error screen per true error
kind, each run as one episode by a chat model with tools, scored on the whole field before and after its edits.

  select   pick cases from the test wells' event sets: per error kind, events whose flagged tracks have errors of that
           kind only, plus control events (no error in the window)
  run      one episode per case with one model in one mode (agent: evidence tools; fixed: the window up front, no
           evidence tools), resumable; writes <out>/<case>/trajectory.json and the pictures the model saw
  report   the runs side by side: target fixed or not, errors introduced, tool use, cost

  python scripts/run/agentic_probe.py select --out work/agentic/probe1 --per-kind 4 --controls 4
  python scripts/run/agentic_probe.py run --cases work/agentic/probe1/cases.json --out work/agentic/probe1/neon_agent \\
      --model google/gemini-4-neon --endpoint openrouter --mode agent --workers 4 --max-cost 25
  python scripts/run/agentic_probe.py report --dir work/agentic/probe1
"""
import argparse, json, os, random, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import config as cfg
from harness.agentic import loop, score as S
from harness.agentic.state import State
from harness.agentic.tools import Env
from harness.eval import taxonomy as T

WELLS = ["01_A1c", "01_A2c", "01_A3c"]
KINDS = ["break", "wrong link", "miss", "artifact", "merge", "split"]
CACHE = ROOT / "work" / "agentic" / "cache"
_cards, _base = {}, {}
_lock = threading.Lock()


def card_of(well):
    with _lock:
        if well not in _cards:
            _cards[well] = cfg.Card(cfg.find_card(well))      # ComplexEye, or a sequence of another collection
        return _cards[well]


def base_of(well):
    card = card_of(well)
    with _lock:
        if well not in _base:
            found = S.base_findings(card, CACHE)
            _base[well] = (found, S.classify(card, found))
        return _base[well]


def errors_of(well):
    """Every error of the tracker with the tracker ids involved and where it is."""
    found, res = base_of(well)
    by_f = {x[0]: x for x in found}
    out = []
    for kind, key, s, e in res["seg"]:
        ids = set()
        if kind == "merge":
            for f in range(s, e + 1):
                ids |= {t for t, rs in by_f[f][4].items() if len(rs) >= 2 and set(key) <= set(rs)}
            o = by_f[s][3][key[0]]
        elif kind == "split":
            for f in range(s, e + 1):
                ids |= set(by_f[f][5].get(key, []))
            o = by_f[s][3][key]
        elif kind == "miss":
            obs = res["clean"].get(key, [])
            before, after = [t for f, t in obs if f < s], [t for f, t in obs if f > e]
            ids = set(before[-1:]) | set(after[:1])
            o = by_f[s][3][key]
        else:
            ids = {key}
            o = by_f[s][2][key]
        out.append({"kind": kind, "key": list(key) if isinstance(key, tuple) else int(key), "first": s, "last": e,
                    "ids": sorted(int(i) for i in ids), "x": float(o[1]), "y": float(o[0])})
    for kind, r, f1, f2, t1, t2, gap in res["link"]:
        o = by_f[f2][3][r]
        out.append({"kind": kind, "ref": int(r), "f1": f1, "f2": f2, "first": f1, "last": f2, "t1": int(t1), "t2": int(t2), "gap": gap,
                    "ids": [int(t1), int(t2)], "x": float(o[1]), "y": float(o[0])})
    return out


def select(a):
    rng = random.Random(a.seed)
    pools, controls = {k: [] for k in KINDS}, []
    for well in WELLS:
        card = card_of(well)
        errs = errors_of(well)
        events = json.loads((ROOT / "work" / "runs" / f"{well}_events_{a.events}" / "events.json").read_text())
        anchors = json.loads((card.workspace / "anchors_endpoint10.json").read_text())
        for ev in events:
            y0, x0, y1, x1 = ev["crop"]
            f0, f1 = ev["frames"]
            inside = [e for e in errs if e["first"] <= f1 and e["last"] >= f0 and x0 <= e["x"] <= x1 and y0 <= e["y"] <= y1]
            own = [e for e in inside if set(e["ids"]) & set(ev["focus"])]
            case = {"id": f"{well}_{ev['id']}", "well": well, "t": ev["t"], "focus": ev["focus"], "frames": ev["frames"], "crop": ev["crop"],
                    "screen_kinds": ev.get("reasons"), "n_other": len(inside) - len(own),
                    "alarms": [al for al in anchors if al["id"] in ev["focus"] and f0 - 1 <= al["t"] <= f1 + 1]}
            # control: a false alarm on these tracks (no error involves them within 3 frames of the window)
            if not own and not any(set(e["ids"]) & set(ev["focus"]) and e["first"] <= f1 + 3 and e["last"] >= f0 - 3 for e in errs):
                controls.append(dict(case, kind="control", targets=[]))
            kinds = {e["kind"] for e in own}
            if len(kinds) == 1 and len(own) <= 2 and next(iter(kinds)) in pools:
                pools[next(iter(kinds))].append(dict(case, kind=next(iter(kinds)), targets=own))
    cases = []
    for kind, pool in list(pools.items()) + [("control", controls)]:
        n = a.controls if kind == "control" else a.per_kind
        by_well = {w: [c for c in pool if c["well"] == w] for w in WELLS}
        for w in by_well:
            rng.shuffle(by_well[w])
        pick, k = [], 0
        per = Counter(c["well"] for c in pool)
        while len(pick) < n and any(by_well.values()):
            w = WELLS[k % len(WELLS)]; k += 1
            if by_well[w]:
                pick.append(by_well[w].pop())
        print(f"{kind}: {len(pool)} pure events ({', '.join(f'{w} {per[w]}' for w in WELLS)}); picked {len(pick)}")
        cases += pick
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} cases -> {a.out / 'cases.json'}")


def env_key():
    if os.environ.get("OPEN_ROUTER_API_KEY"):
        return os.environ["OPEN_ROUTER_API_KEY"]
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPEN_ROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPEN_ROUTER_API_KEY in the environment or .env")


def episode(case, a, client, extra, spent):
    d = a.out / case["id"]
    tj = d / "trajectory.json"
    if tj.exists():
        old = json.loads(tj.read_text())
        if old["status"] != "api_error":       # an episode the endpoint cut short is run again
            return old
    with _lock:
        if a.max_cost and spent[0] >= a.max_cost:
            return None
    card = card_of(case["well"])
    found, res = base_of(case["well"])
    state = State(card)
    env = Env(case, state, d, mode=a.mode, max_calls=6 if a.mode == "fixed" else a.max_calls, version=a.harness)
    env.inline = a.inline
    env.no_prefetch = a.no_prefetch
    env.visual_verify = a.visual_verify
    env.dropped = {t for t in a.drop_tools.split(",") if t}
    env.no_report = a.no_report
    log = lambda s: print(time.strftime("%H:%M:%S") + s, flush=True)
    seed = None if a.seed is None else a.seed * 100003 + int.from_bytes(case["id"].encode()[-6:], "big") % 100003
    traj = loop.run(client, a.model, env, extra_body=extra, max_tokens=a.max_tokens, temperature=a.temperature, log=log, seed=seed,
                    max_turns=a.max_turns, keep_reasoning=a.keep_reasoning, think_retry=a.think_retry)
    traj["case"] = case
    try:
        sc = S.diff(found, res, state)
        ia = sc.pop("items_after")
        sc["targets"] = [dict(zip(("left", "of"), S.target_left(t, ia, found))) for t in case["targets"]]
        traj["score"] = sc
    except Exception as ex:
        traj["score_error"] = f"{type(ex).__name__}: {ex}"
    traj["tool_log"] = [{k: v for k, v in l.items()} for l in env.log]
    tj.write_text(json.dumps(traj, indent=1, default=str))
    with _lock:
        spent[0] += traj["cost"]
    sc = traj.get("score") or {}
    log(f" {case['id']} [{case['kind']}] {traj['status']} {(traj['finish'] or {}).get('decision')} calls {traj['calls']} "
        f"errors {sc.get('total_before')} -> {sc.get('total_after')} targets {sc.get('targets')} ${traj['cost']:.2f} (total ${spent[0]:.2f})")
    return traj


def client_of(a):
    """-> (client, extra_body) for --endpoint (openrouter or a local server's base URL); sets a.temperature to 0 for a
    local server when none is given."""
    from openai import OpenAI
    if a.endpoint == "openrouter":
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_key(), timeout=900, max_retries=3)
        extra = {"usage": {"include": True}}
        if a.effort:
            extra["reasoning"] = {"effort": a.effort}
        if a.service_tier:             # e.g. flex: the provider's cheaper, lower-priority endpoint of the same model
            extra["service_tier"] = a.service_tier
        if a.provider:
            extra["provider"] = {"only": a.provider.split(",")}
    else:
        client = OpenAI(base_url=a.endpoint, api_key="none", timeout=1800, max_retries=2)
        if a.temperature is None:      # a local model answers greedily unless told otherwise: without this vLLM samples
            a.temperature = 0.0        # with the model's generation_config (Qwen3.8: temperature 1.0), as probe 1 first did
        extra = {"chat_template_kwargs": {"enable_thinking": not a.no_thinking}}
        if a.effort and not a.no_thinking:     # Qwen3.8's template: reasoning_effort xhigh (default), medium, low (2026-11-27)
            extra["chat_template_kwargs"]["reasoning_effort"] = a.effort
    return client, extra


def run(a):
    cases = json.loads(a.cases.read_text())
    if a.only:
        hit = lambda c: [i for i, s in enumerate(a.only) if s in c["id"] or s == c["kind"]]
        cases = sorted((c for c in cases if hit(c)), key=lambda c: hit(c)[0])      # in the order --only names them
    cases = cases[: a.limit] if a.limit else cases
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        cases = [c for j, c in enumerate(cases) if j % n == k]
    client, extra = client_of(a)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    for w in {c["well"] for c in cases}:
        base_of(w)
    spent = [0.0]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda c: episode(c, a, client, extra, spent), cases))
    done = [r for r in res if r]
    print(f"{len(done)} of {len(cases)} episodes; cost ${sum(r['cost'] for r in done):.2f}")


def outcome(t):
    """One word for an episode: what happened to the case's target, and whether anything else broke."""
    sc, case = t.get("score") or {}, t["case"]
    if t["status"] == "api_error":
        return "api error"
    if not sc:
        return "error"
    net = sc["total_after"] - sc["total_before"]
    if case["kind"] == "control":
        return "left alone" if not t["version"] else ("harmless edit" if net <= 0 and not sc["introduced"] else "damaged")
    left, of = sum(x["left"] for x in sc["targets"]), sum(x["of"] for x in sc["targets"])
    core = "fixed" if left == 0 else "partly" if left < of else "not fixed"
    return core + (f" +{len(sc['introduced'])} new" if sc["introduced"] else "")


def reference(cases, name):
    """What an existing whole-field composition (work/composed/<well>_alarm10w25_<name>) left of each case's target:
    {case id: "fixed" | "partly" | "not fixed"}. That tracking is all events of the well answered and composed, so it
    is a reference point, not the same task."""
    import pickle
    from harness.parallel import pmap
    out = {}
    for well in sorted({c["well"] for c in cases}):
        d = ROOT / "work" / "composed" / f"{well}_alarm10w25_{name}" / "SEG"
        if not d.exists():
            continue
        card = card_of(well)
        base, _ = base_of(well)
        pk = CACHE / f"{well}_{name}_findings.pkl"
        if pk.exists():
            found = pickle.loads(pk.read_bytes())
        else:
            found = pmap(T._findings_of_files, [(f, str(d), str(card.gt(card.reference) / "SEG")) for f in range(card.n_frames)], 16)
            pk.write_bytes(pickle.dumps(found))
        ia = S.items(found, T.classify_findings(found))
        for c in cases:
            if c["well"] == well and c["targets"]:
                lo = [S.target_left(t, ia, base) for t in c["targets"]]
                left, of = sum(x[0] for x in lo), sum(x[1] for x in lo)
                out[c["id"]] = "fixed" if left == 0 else "partly" if left < of else "not fixed"
    return out


def report(a):
    runs = sorted(p.parent for p in a.dir.glob("*/run.json"))
    cases = json.loads((a.dir / "cases.json").read_text())
    rows, summary = [], {}
    refs = {name: reference(cases, name) for name in ("track10", "oracle")}
    for r in runs:
        ts = {p.parent.name: json.loads(p.read_text()) for p in r.glob("*/trajectory.json")}
        failed = sum(1 for t in ts.values() if t["status"] == "api_error")
        cost_all = round(sum(t["cost"] for t in ts.values()), 2)
        ts = {k: t for k, t in ts.items() if t["status"] != "api_error"}      # cut short by the endpoint: not a result
        tools, agg = Counter(), Counter()
        for c in cases:
            t = ts.get(c["id"])
            if not t:
                continue
            o = outcome(t)
            names = [x["name"] for x in t.get("tool_log", [])]
            tools.update(names)
            agg[(c["kind"], o.split(" +")[0])] += 1
            sc = t.get("score") or {}
            rows.append({"run": r.name, "case": c["id"], "kind": c["kind"], "outcome": o, "status": t["status"],
                         "decision": (t["finish"] or {}).get("decision"), "confidence": (t["finish"] or {}).get("confidence"),
                         "calls": t["calls"], "tools": dict(Counter(names)), "errors": [sc.get("total_before"), sc.get("total_after")],
                         "fixed": len(sc.get("fixed") or []), "introduced": len(sc.get("introduced") or []),
                         "cost": round(t["cost"], 3), "seconds": t["seconds"], "tokens_in": t["usage"]["in"], "tokens_out": t["usage"]["out"]})
        summary[r.name] = {"episodes": len(ts), "api_errors": failed, "cost": cost_all, "tools": dict(tools),
                           "status": dict(Counter(t["status"] for t in ts.values())),
                           "by_kind": {k: {o: n for (kk, o), n in agg.items() if kk == k} for k in KINDS + ["control"]},
                           "net_errors": sum((t.get("score") or {}).get("total_after", 0) - (t.get("score") or {}).get("total_before", 0) for t in ts.values())}
    (a.dir / "report.json").write_text(json.dumps({"summary": summary, "rows": rows, "reference": refs}, indent=1))
    for name, r in refs.items():
        print(f"\n== reference {name} (round 1, all events composed): " + ", ".join(
            f"{k} {sum(1 for c in cases if c['kind'] == k and r.get(c['id']) == 'fixed')}/{sum(1 for c in cases if c['kind'] == k and c['id'] in r)}" for k in KINDS))
    for name, s in summary.items():
        print(f"\n== {name}: {s['episodes']} episodes {s['status']} (+{s['api_errors']} cut short by the endpoint), ${s['cost']}, net errors {s['net_errors']:+d}, tool calls {s['tools']}")
        for k, v in s["by_kind"].items():
            print(f"   {k:11s} {v}")
    print(f"\n{'case':28s} {'kind':11s} " + " | ".join(f"{r.name:22s}" for r in runs) + " | track10    | oracle")
    for c in cases:
        cells = []
        for r in runs:
            row = next((x for x in rows if x["run"] == r.name and x["case"] == c["id"]), None)
            cells.append(f"{(row['outcome'] + ' (' + str(row['calls']) + ')') if row else '-':22s}")
        print(f"{c['id']:28s} {c['kind']:11s} " + " | ".join(cells) + f" | {refs['track10'].get(c['id'], '-'):10s} | {refs['oracle'].get(c['id'], '-')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--out", type=Path, required=True); p.add_argument("--events", default="alarm10w25")
    p.add_argument("--per-kind", type=int, default=4); p.add_argument("--controls", type=int, default=4); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("run")
    p.add_argument("--cases", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True); p.add_argument("--endpoint", default="openrouter", help="openrouter, or the base URL of a local server")
    p.add_argument("--mode", choices=["agent", "fixed", "hybrid", "near"], default="agent"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-calls", type=int, default=24); p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--temperature", type=float); p.add_argument("--effort"); p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--max-cost", type=float, default=0, help="stop starting episodes once this many $ are spent")
    p.add_argument("--service-tier", default="", help="OpenRouter service tier (flex, priority); the tier that served each turn is kept in the trajectory")
    p.add_argument("--provider", default="", help="OpenRouter: only these providers, comma-separated (the flex endpoint of an OpenAI model is at openai)")
    p.add_argument("--harness", type=int, default=1, help="1: the tools of probe 1; 2: thinned frames, capped zoom, lineage with "
                   "candidates (no find_candidates), the flagged tracks' lives in the first message, a report after each edit; 3: v2 and, "
                   "after a split, how far the parts move to their tracks before and after the split frame, as assigned and exchanged")
    p.add_argument("--shard", default="", help="i/n: run only the cases whose index modulo n is i (several processes in parallel)")
    p.add_argument("--seed", type=int, default=None, help="sampling seed sent to the server")
    p.add_argument("--inline", action="store_true", help="pictures inside the tool results (the format the student is trained on)")
    p.add_argument("--no-prefetch", action="store_true", help="harness v2 without the flagged tracks' lives in the first message (ablation)")
    p.add_argument("--drop-tools", default="", help="ablation: evidence tools that are not offered, comma-separated (zoom_in, inspect_frames, inspect_motion, inspect_lineage, run_sam)")
    p.add_argument("--no-report", action="store_true", help="ablation: apply_edit without the report on the changed tracks")
    p.add_argument("--visual-verify", action="store_true", help="closed-loop visual verification: apply_edit returns post-edit pictures around the edited frames")
    p.add_argument("--max-turns", type=int, default=60, help="model turns before the episode is cut off (small models can loop)")
    p.add_argument("--keep-reasoning", action="store_true", help="send each turn's reasoning back with the history (a local "
                   "server with thinking on: Qwen3.8's template then keeps it in the turn's <think> block; without this flag "
                   "the earlier turns come back with an empty one)")
    p.add_argument("--think-retry", type=int, default=0, help="a local server with thinking on: a turn the token limit cut before "
                   "it made a call is asked once more with thinking off and this many tokens, and its reasoning is not sent "
                   "back (harness.agentic.loop.turns); 0: the cut turn stays in the history and the loop nudges")
    p.add_argument("--limit", type=int, default=0); p.add_argument("--only", nargs="*")
    p = sub.add_parser("report")
    p.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    {"select": select, "run": run, "report": report}[a.cmd](a)
