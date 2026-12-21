"""ms-swift plugin: the agentic harness as the environment of multi-turn GRPO (2026-11-25).

  swift rlhf --rlhf_type grpo --external_plugins harness/agentic/grpo.py --multi_turn_scheduler agentic_harness \
      --use_gym_env true --max_turns 16 ...                       (scripts/train/grpo_agentic.sh)

A dataset row (scripts/train/agentic_grpo_data.py) holds an episode's start as the student sees it at evaluation
(harness v2, agent mode, no thinking, pictures inside the tool results): the system prompt, the first user turn with its
picture, the tool schemas, and the case as JSON (column `case`). Per rollout the scheduler builds the case's State and
Env, reads the tool calls of each completion (Qwen3's XML format; values converted by the tool schema, as vLLM's
qwen3_coder parser does), runs them, and appends the results as tool messages with their pictures. The episode ends
at finish, at a turn without a tool call or cut at --max_completion_length (the evaluation loop would nudge; here
it ends without finish) or at --max_turns. The reward goes to rollout_infos["total_reward"] (use_gym_env):

  R = 1 [target removed; false alarm: no new error] + 0.1 min(errors fixed, 4) - min(new errors, 3)
      - 0.05 per evidence call - 0.1 per failed call - 0.5 without finish

(scripts/train/agentic_pairs.py's reward, with the new errors capped so that one wild sample does not flatten the
advantages of the rest of its group). Each finished rollout is written to <HARNESS_GRPO_OUT>/<case>_<uuid>/ as
trajectory.json in agentic_probe.py's format, so agentic_calls.py and the other readers work on it.

  env: HARNESS_GRPO_OUT (work/agentic/grpo/roll), HARNESS_GRPO_MAX_CALLS (16), HARNESS_GRPO_THREADS (16),
       HARNESS_GRPO_CALL_COST (0.05 per evidence call),
       HARNESS_SAM_URL (the SAM2 service, as for every run)
"""
import ast, asyncio, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import config as cfg                      # noqa: E402
from harness.agentic import score as S                  # noqa: E402
from harness.agentic.state import State                 # noqa: E402
from harness.agentic.tools import Env, schemas          # noqa: E402
from harness.eval import taxonomy as T                  # noqa: E402

EV = ("zoom_in", "inspect_frames", "inspect_motion", "inspect_lineage", "find_candidates", "run_sam")
CACHE = ROOT / "work" / "agentic" / "cache"
RX_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
RX_FN = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
RX_PAR = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)
TYPES = {t["function"]["name"]: {k: v.get("type") for k, v in t["function"]["parameters"]["properties"].items()}
         for t in schemas("agent", 2)}


def _value(v, typ):
    """A parameter's text -> its value by the schema type (as vLLM's qwen3_coder parser converts it)."""
    if v.startswith("\n"):
        v = v[1:]
    if v.endswith("\n"):
        v = v[:-1]
    if v.strip().lower() == "null":
        return None
    try:
        if typ == "string":
            return v
        if typ == "integer":
            return int(float(v.strip()))
        if typ == "number":
            x = float(v.strip())
            return int(x) if x.is_integer() and "." not in v else x
        if typ == "boolean":
            return v.strip().lower() == "true"
    except ValueError:
        return v
    for conv in (json.loads, ast.literal_eval):
        try:
            return conv(v.strip())
        except Exception:
            pass
    return v


def parse_calls(text):
    """[(name, arguments as a JSON string)] of the complete tool calls in a completion; a block without a function
    is skipped (the server's parser would leave it as text)."""
    out = []
    for block in RX_CALL.findall(text or ""):
        m = RX_FN.search(block)
        if not m:
            continue
        name = m.group(1).strip()
        types = TYPES.get(name, {})
        args = {p.strip(): _value(v, types.get(p.strip())) for p, v in RX_PAR.findall(m.group(2))}
        out.append((name, json.dumps(args, ensure_ascii=False)))
    return out


CALL_COST = float(os.environ.get("HARNESS_GRPO_CALL_COST", 0.05))


def reward(case, sc, log, status):
    """-> (R, parts) for a scored episode (sc as agentic_probe.py's traj["score"])."""
    clean = (sum(x["left"] for x in sc["targets"]) == 0) if case["targets"] else True
    new = len(sc["introduced"])
    ev = sum(1 for l in log if l["name"] in EV)
    failed = sum(1 for l in log if l["status"] == "error")
    r = (1.0 if clean else 0.0) + 0.1 * min(len(sc["fixed"]), 4) - min(new, 3) - CALL_COST * ev - 0.1 * failed \
        - (0.5 if status != "finished" else 0.0)
    return r, {"clean": clean, "new": new, "fixed": len(sc["fixed"]), "evidence_calls": ev, "failed": failed}


class Wells:
    """Cards and the tracker's findings per well, loaded once per process."""

    def __init__(self):
        self.cards, self.base = {}, {}
        self.lock = threading.Lock()

    def card(self, well):
        with self.lock:
            if well not in self.cards:
                self.cards[well] = cfg.Card(cfg.find_card(well))
            return self.cards[well]

    def findings(self, well):
        card = self.card(well)
        with self.lock:
            if well not in self.base:
                found = S.base_findings(card, CACHE)
                self.base[well] = (found, S.classify(card, found))
            return self.base[well]


try:
    from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns
except ImportError:          # imported outside ms-swift (tests): the parser and the reward only
    MultiTurnScheduler, multi_turns = object, None


class HarnessScheduler(MultiTurnScheduler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out = Path(os.environ.get("HARNESS_GRPO_OUT", ROOT / "work" / "agentic" / "grpo" / "roll"))
        self.max_calls = int(os.environ.get("HARNESS_GRPO_MAX_CALLS", 16))
        self.pool = ThreadPoolExecutor(int(os.environ.get("HARNESS_GRPO_THREADS", 16)))
        self.wells = Wells()
        self.eps = {}

    # ---- hooks (colocate: run_multi_turn; server: run)

    async def on_trajectory_start(self, requests):
        loop = asyncio.get_running_loop()
        await asyncio.gather(*[loop.run_in_executor(self.pool, self._start, r) for r in requests])

    async def on_turn_end(self, infer_request, response_choice, current_turn):
        ep = self.eps.get(infer_request.uuid)
        if ep is None:
            return {"done": True, "rollout_infos": {"total_reward": -1.0}}
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.pool, self._turn, infer_request, response_choice, current_turn, ep)

    def step(self, infer_request, response_choice, current_turn):
        ep = self.eps.get(infer_request.uuid)
        images = list(infer_request.images or [])
        for res, pics in (ep or {}).get("pending", []):
            infer_request.messages.append({"role": "tool", "content": res + "<image>" * len(pics)})
            images += pics
        infer_request.images = images
        if ep:
            ep["pending"] = []
        return {"infer_request": infer_request, "rollout_infos": {"images": images}}

    def check_finished(self, infer_request, response_choice, current_turn):
        return False                      # on_turn_end decides

    # ---- work

    def _start(self, req):
        case = json.loads((req.data_dict or {})["case"])
        d = self.out / f"{case['id']}_{str(req.uuid)[:12]}"
        env = Env(case, State(self.wells.card(case["well"])), d, mode="agent", max_calls=self.max_calls, version=2)
        env.inline = True
        msgs = req.messages
        self.eps[req.uuid] = {"env": env, "case": case, "dir": d, "turns": [], "pending": [], "t0": time.time(),
                              "system": msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else "",
                              "start": {"text": next((m["content"] for m in msgs if m["role"] == "user"), "").replace("<image>", ""),
                                        "images": list(req.images or [])}}

    def _turn(self, req, choice, turn, ep):
        env = ep["env"]
        text = choice.message.content or ""
        calls = parse_calls(text) if choice.finish_reason != "length" else []
        rec = {"turn": turn - 1, "reasoning": "", "content": RX_CALL.sub("", text).strip(), "calls": [],
               "finish_reason": choice.finish_reason, "t": round(time.time() - ep["t0"], 1)}
        ep["turns"].append(rec)
        t0 = time.time()
        for name, args in calls:
            res, pics = env.call(name, args)
            rec["calls"].append({"name": name, "arguments": args, "result": res, "images": pics})
            ep["pending"].append((res, pics))
        rec["tool_s"] = round(time.time() - t0, 2)
        status = "finished" if env.finished else "no_call" if not calls else \
            "max_turns" if self.max_turns and turn >= self.max_turns else None
        if status is None:
            return {"done": False}
        return {"done": True, "rollout_infos": self._end(req, ep, status)}

    def _end(self, req, ep, status):
        env, case = ep["env"], ep["case"]
        traj = {"model": "grpo", "mode": "agent", "system": ep["system"], "start": ep["start"], "turns": ep["turns"],
                "status": status, "finish": env.finished, "calls": env.calls, "seconds": round(time.time() - ep["t0"], 1),
                "version": env.s.version, "edits": [l for c in env.s.commits for l in c["log"]], "case": case,
                "usage": {"in": 0, "out": 0, "cached": 0, "reasoning": 0}, "cost": 0.0}
        try:
            found, res = self.wells.findings(case["well"])
            sc = S.diff(found, res, env.s)
            ia = sc.pop("items_after")
            sc["targets"] = [dict(zip(("left", "of"), S.target_left(t, ia, found))) for t in case["targets"]]
            traj["score"] = sc
            r, parts = reward(case, sc, env.log, status)
        except Exception as ex:
            traj["score_error"] = f"{type(ex).__name__}: {ex}"
            r, parts = 0.0, {}
        traj["reward"], traj["reward_parts"] = r, parts
        traj["tool_log"] = list(env.log)
        try:
            (ep["dir"] / "trajectory.json").write_text(json.dumps(traj, indent=1, default=str))
        except Exception:
            pass
        self.eps.pop(req.uuid, None)
        return {"total_reward": float(r), "images": list(req.images or []), "status": status,
                "clean": int(bool(parts.get("clean"))), "new_errors": parts.get("new", 0),
                "evidence_calls": parts.get("evidence_calls", 0)}


if multi_turns is not None:
    multi_turns["agentic_harness"] = HarnessScheduler
