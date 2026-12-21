"""The value of each observation of a recorded episode (2026-11-25): which tool calls changed what a model can decide.

For a finished trajectory, take every turn boundary b before its first edit: the conversation up to and including the
tool results of turns 0..b-1. At each boundary a decider model is told to decide now, with only apply_edit and finish
left (temporary SAM2 masks made so far are replayed, so it can use them), K times; each forced decision is scored on
the whole field like an episode. success(b) is the share of the K decisions that remove the case's target errors
without a new error.

  value of turn b = success(b + 1) - success(b)     (what that turn's observations added)
  sufficient prefix = the first boundary from which success stays at its best

The decider is the student model (the base Qwen, without thinking unless --thinking): the curve says which observations
it needs, not which a stronger model needs.

  python scripts/run/agentic_voi.py --runs work/agentic/probe1/carbon_agent ... --cases work/agentic/probe1/cases.json \\
      --out work/agentic/voi1 --endpoint http://127.0.0.1:8013/v1 --samples 4 --temperature 0.8 --workers 24
"""
import argparse, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.agentic import loop, score as S
from harness.agentic.state import State
from harness.agentic.tools import Env, schemas
from scripts.run.agentic_probe import base_of, card_of

FORCE = ("Decide now from what you have seen so far: no more evidence tools are available. Commit your repair with "
         "apply_edit and then call finish, or call finish with no_error (the tracker is right here) or unresolved (you "
         "cannot tell).")
_lock = threading.Lock()
_sam = {}                 # (case, turn, call) -> the temporary mask a replayed run_sam call made


def first_edit_turn(traj):
    for j, tr in enumerate(traj["turns"]):
        if any(c["name"] in ("apply_edit", "finish") for c in tr["calls"]):
            return j
    return len(traj["turns"])


def outcome(case, sc, ia_left):
    left = sum(x[0] for x in ia_left)
    of = sum(x[1] for x in ia_left)
    if not case["targets"]:
        return {"success": int(not sc["introduced"]), "fixed_target": None}
    return {"success": int(left == 0 and not sc["introduced"]), "fixed_target": int(left == 0)}


def probe(traj, version, b, k, a, client, out_dir):
    case = traj["case"]
    card = card_of(case["well"])
    found, res = base_of(case["well"])
    state = State(card)
    d = out_dir / f"b{b:02d}_s{k}"
    env = Env(case, state, d, mode="agent", max_calls=4, version=version)
    n_prev = 0
    for tr in traj["turns"][:b]:          # temporary masks the model may use; evidence pictures need not be redrawn
        for ci, c in enumerate(tr["calls"]):
            n_prev += 1
            if c["name"] == "run_sam":
                key = (case["id"], tr["turn"], ci)
                with _lock:
                    got = _sam.get(key)
                if got is None:
                    before = set(state.temp)
                    env.call("run_sam", c["arguments"])
                    new = [m for m in state.temp if m not in before]
                    got = state.temp[new[0]] if new else None
                    with _lock:
                        _sam[key] = got
                else:
                    state.add_temp(got["frames"], got["score"])
                if got is None:          # the call made no mask; keep the numbering of later masks
                    state.temp[f"m{len(state.temp) + 1}"] = {"frames": {}, "score": {}}
    env.n_obs, env.calls, env.log = n_prev, 0, []
    env.inline = a.inline
    env.allowed = {"apply_edit", "finish"}
    msgs = loop.messages_of(traj, b, inline=a.inline) + [{"role": "user", "content": FORCE}]
    tools = [t for t in schemas("agent", version, env.s.divides) if t["function"]["name"] in env.allowed]
    t = {"model": a.model, "turns": [], "usage": {"in": 0, "out": 0, "cached": 0, "reasoning": 0}, "cost": 0.0, "status": "running"}
    extra = {"chat_template_kwargs": {"enable_thinking": a.thinking}}
    seed = (abs(hash((case["id"], b))) % 100000) * 10 + k
    loop.turns(client, a.model, env, msgs, tools, t, extra, a.max_tokens or (40000 if a.thinking else 2000), a.temperature, 4, None, seed)
    sc = S.diff(found, res, state)
    ia = sc.pop("items_after")
    left = [S.target_left(x, ia, found) for x in case["targets"]]
    o = outcome(case, sc, left)
    return {"b": b, "k": k, "status": t["status"], "decision": (env.finished or {}).get("decision"), **o,
            "fixed": len(sc["fixed"]), "introduced": len(sc["introduced"]), "edits": [l for c in state.commits for l in c["log"]],
            "out_tokens": t["usage"]["out"], "reasoning_tokens": t["usage"]["reasoning"], "error": t.get("error"),
            "cut": int(any(tr.get("finish_reason") == "length" for tr in t["turns"])),
            "turns": [{"content": tr["content"], "calls": tr["calls"]} for tr in t["turns"]] if a.keep_turns else None}


def main():
    from openai import OpenAI
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8013/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only-success", action="store_true", help="only trajectories that removed their target")
    ap.add_argument("--inline", action="store_true", help="the decider sees the pictures inside the tool results (the student's format)")
    ap.add_argument("--keep-turns", action="store_true", help="store the forced decisions' turns (to build training rows from)")
    ap.add_argument("--shard", default="", help="i/n: only these trajectories")
    ap.add_argument("--thinking", action="store_true", help="the decider thinks before it decides (default: no thinking)")
    ap.add_argument("--max-tokens", type=int, default=0, help="per turn (default 2000, with --thinking 40000)")
    a = ap.parse_args()
    client = OpenAI(base_url=a.endpoint, api_key="none", timeout=1800, max_retries=2)
    jobs = []
    for run in a.runs:
        meta = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
        version = int(meta.get("harness", 1) or 1)
        for p in sorted(run.glob("*/trajectory.json")):
            traj = json.loads(p.read_text())
            if traj["status"] != "finished":
                continue
            sc = traj.get("score") or {}
            if a.only_success and traj["case"]["targets"] and sum(x["left"] for x in sc.get("targets", [])) > 0:
                continue
            J = first_edit_turn(traj)
            od = a.out / run.name / traj["case"]["id"]
            done = od / "voi.json"
            if done.exists():
                continue
            jobs.append((run.name, traj, version, J, od))
    if a.shard:
        si, sn = map(int, a.shard.split("/"))
        jobs = [j for n, j in enumerate(jobs) if n % sn == si]
    for w in {j[1]["case"]["well"] for j in jobs}:
        base_of(w)
    print(f"{len(jobs)} trajectories, {sum(j[3] + 1 for j in jobs) * a.samples} forced decisions", flush=True)
    tasks = [(j, b, k) for j in jobs for b in range(j[3] + 1) for k in range(a.samples)]
    results = {id(j[1]): [] for j in jobs}
    left = {id(j[1]): (j[3] + 1) * a.samples for j in jobs}
    done_n = [0]

    def write(job):
        rname, traj, version, J, od = job
        rs = sorted(results[id(traj)], key=lambda r: (r["b"], r["k"]))
        curve = []
        for b in range(J + 1):
            got = [r for r in rs if r["b"] == b and r["status"] != "error"]
            curve.append(round(sum(r.get("success", 0) for r in got) / max(1, len(got)), 3))
        od.mkdir(parents=True, exist_ok=True)
        own = traj.get("score") or {}
        own_ok = (sum(x["left"] for x in own.get("targets", [])) == 0 and not own.get("introduced")) if traj["case"]["targets"] \
            else not own.get("introduced")
        (od / "voi.json").write_text(json.dumps({"run": rname, "case": traj["case"]["id"], "kind": traj["case"]["kind"],
                                                  "first_edit_turn": J, "curve": curve, "probes": rs,
                                                  "turn_calls": [[c["name"] for c in tr["calls"]] for tr in traj["turns"][:J]],
                                                  "own_success": int(bool(own_ok))}, indent=1))

    def one(t):
        job, b, k = t
        traj = job[1]
        try:
            r = probe(traj, job[2], b, k, a, client, job[4])
        except Exception as ex:
            r = {"b": b, "k": k, "status": "error", "error": f"{type(ex).__name__}: {ex}"}
        with _lock:
            results[id(traj)].append(r)
            left[id(traj)] -= 1
            last = left[id(traj)] == 0
            done_n[0] += 1
            n = done_n[0]
        if last:                  # every probe of this trajectory is in: write it now
            write(job)
        if n % 50 == 0:
            print(f"{time.strftime('%H:%M:%S')} {n}/{len(tasks)} forced decisions ({time.time() - t0:.0f} s)", flush=True)
        return r

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, tasks))
    print("done", flush=True)


if __name__ == "__main__":
    main()
