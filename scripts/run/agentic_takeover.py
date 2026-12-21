"""Teacher takeover on the student's failed episodes (2026-11-25), DAgger style: the student's evidence turns before its
first edit are kept, and the teacher continues from there with every tool (it may look further) until finish. A
takeover that removes the target without a new error is a correction from the student's own state: training rows are
the student's turns + the teacher's turns (agentic_curate.py reads them like any trajectory; reasoning is not trained).

  python scripts/run/agentic_takeover.py --student work/agentic/train1/sft1_s1 --out work/agentic/train1/takeover_sft1 \\
      --endpoint http://127.0.0.1:8013/v1 --workers 48 [--thinking --max-tokens 24000]

Forks (2026-11-26): with --which all or clean the same replay serves every finished episode, or the clean ones, and
the model that continues can be the student itself. Several continuations of one recorded prefix (one --out and --seed
each) differ only from the first edit on, so a preference pair made of them puts the difference on the decision and
not on the evidence calls before it (scripts/train/agentic_pairs.py --fork).

  python scripts/run/agentic_takeover.py --student work/agentic/train1/sol62_v2 --which clean --seed 1 \\
      --out work/agentic/train1/v3_fork_sol_k1 --endpoint http://127.0.0.1:8041/v1 --max-tokens 4000

Forks with thinking (2026-12-11): --effort low --keep-reasoning continues episodes that were sampled that way
(agentic_probe.py run --effort low --keep-reasoning). The prefix goes to the server with its reasoning, the
continuation's reasoning is sent back turn by turn, and the recorded prefix turns keep their reasoning, so the fork
is a row like its origin. Only origins in which every turn made a call are continued.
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
from scripts.run.agentic_voi import first_edit_turn

_lock = threading.Lock()


def failed(t):
    """A finished, scored episode that left its target or made a new error."""
    sc = t.get("score") or {}
    if not sc or t["status"] != "finished":
        return False
    if t["case"]["targets"]:
        return sum(x["left"] for x in sc["targets"]) > 0 or bool(sc["introduced"])
    return bool(sc["introduced"])


def takeover(t, a, client):
    case = t["case"]
    out = a.out / case["id"]
    if (out / "trajectory.json").exists():
        return None
    card = card_of(case["well"])
    found, res = base_of(case["well"])
    state = State(card)
    env = Env(case, state, out, mode="agent", max_calls=a.max_calls, version=2)
    env.inline = True
    env.visual_verify = a.visual_verify
    J = first_edit_turn(t)
    n_prev = 0
    for tr in t["turns"][:J]:             # the student's temporary masks, so the teacher can use them
        for c in tr["calls"]:
            n_prev += 1
            if c["name"] == "run_sam":
                before = len(state.temp)
                env.call("run_sam", c["arguments"])
                if len(state.temp) == before and "| ok]" in (c.get("result") or "").split("\n")[0]:
                    state.temp[f"m{before + 1}"] = {"frames": {}, "score": {}}      # no mask this time: keep later masks' numbers
    env.n_obs, env.calls = n_prev, n_prev
    env.log = []
    msgs = loop.messages_of(t, J, inline=True, reasoning=a.keep_reasoning)
    sysm = loop.system_prompt(env) if a.visual_verify else t["system"]
    if a.visual_verify and msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = sysm
    traj = {"model": a.model, "mode": "agent", "system": sysm, "start": t["start"], "turns": [],
            "usage": {"in": 0, "out": 0, "cached": 0, "reasoning": 0}, "cost": 0.0, "status": "running",
            "takeover": {"from": str(a.student), "cut": J}}
    extra = {"chat_template_kwargs": {"enable_thinking": bool(a.thinking or a.effort)}}
    if a.effort:
        extra["chat_template_kwargs"]["reasoning_effort"] = a.effort
    seed = a.seed * 100003 + int.from_bytes(case["id"].encode()[-6:], "big") % 100003 if a.seed is not None else abs(hash(case["id"])) % 100000
    loop.turns(client, a.model, env, msgs, schemas("agent", 2, env.s.divides), traj, extra, a.max_tokens, a.temperature, a.max_turns, None, seed,
               a.keep_reasoning)
    # the full trajectory: the student's turns before the cut, then the teacher's
    traj["turns"] = ([dict(tr, by="student") if a.keep_reasoning else dict(tr, reasoning="", by="student") for tr in t["turns"][:J]]
                     + [dict(tr, by="teacher") for tr in traj["turns"]])
    for k, tr in enumerate(traj["turns"]):
        tr["turn"] = k
    traj.update(finish=env.finished, calls=env.calls, version=state.version, case=case, tool_log=env.log,
                edits=[l for c in state.commits for l in c["log"]])
    sc = S.diff(found, res, state)
    ia = sc.pop("items_after")
    sc["targets"] = [dict(zip(("left", "of"), S.target_left(x, ia, found))) for x in case["targets"]]
    traj["score"] = sc
    out.mkdir(parents=True, exist_ok=True)
    (out / "trajectory.json").write_text(json.dumps(traj, indent=1, default=str))
    return traj


def main():
    from openai import OpenAI
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8013/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--effort", help="reasoning effort of a local server's template (turns thinking on)")
    ap.add_argument("--keep-reasoning", action="store_true",
                    help="send the reasoning of the prefix and of each new turn back with the history, and keep the prefix's in the record")
    ap.add_argument("--max-tokens", type=int, default=24000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-calls", type=int, default=16)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--reverse", action="store_true", help="work through the failures from the last one")
    ap.add_argument("--until", default="", help="HH:MM: start no new takeover after this time")
    ap.add_argument("--which", choices=("failed", "all", "clean"), default="failed",
                    help="episodes to continue: the failed ones (takeover), every finished one, or the clean ones (forks)")
    ap.add_argument("--seed", type=int, default=None, help="sampling seed (one per fork run)")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--cases", type=Path, help="only the cases of this file")
    ap.add_argument("--visual-verify", action="store_true",
                    help="return local post-edit visual verification crops from apply_edit and update system prompt")
    a = ap.parse_args()
    client = OpenAI(base_url=a.endpoint, api_key="none", timeout=3600, max_retries=2)
    trajs = [json.loads(p.read_text()) for p in sorted(a.student.glob("*/trajectory.json"))]
    done = lambda t: t["status"] == "finished" and t.get("score")
    todo = [t for t in trajs if (failed(t) if a.which == "failed" else done(t) and (a.which == "all" or not failed(t)))]
    if a.keep_reasoning:      # a turn without a call was cut or nudged: such an origin is no row (agentic_pairs.usable)
        todo = [t for t in todo if t.get("keep_reasoning") and all(tr["calls"] for tr in t["turns"])]
    if a.cases:
        ids = {c["id"] for c in json.loads(a.cases.read_text())}
        todo = [t for t in todo if t["case"]["id"] in ids]
    if a.reverse:            # a second process on another server takes the list from the other end
        todo = todo[::-1]
    for w in {t["case"]["well"] for t in todo}:
        base_of(w)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()} | {"harness": 2}, indent=1))
    print(f"{len(todo)} episodes to continue ({a.which}) of {len(trajs)}", flush=True)
    n = [0, 0]

    def one(t):
        if a.until and time.strftime("%H:%M") >= a.until and time.strftime("%H:%M") < "12:00":
            return
        if (a.out / t["case"]["id"] / "trajectory.json").exists():
            return
        try:
            r = takeover(t, a, client)
        except Exception as ex:
            print(f"{t['case']['id']}: {type(ex).__name__}: {ex}", flush=True)
            return
        if r is None:
            return
        ok = not failed(r)
        with _lock:
            n[0] += 1; n[1] += ok
        print(f"{time.strftime('%H:%M:%S')} {t['case']['id']} [{t['case']['kind']}] takeover {'fixed' if ok else 'not fixed'} "
              f"({n[1]}/{n[0]})", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()
