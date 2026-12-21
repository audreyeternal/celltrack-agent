"""The repair cases of the agentic harness in a general coding-agent harness (Codex CLI), to tell what the harness
itself is worth (2026-12-03). The model, the cases and the scoring are those of scripts/run/agentic_probe.py; only
the harness around the model changes. Two arms:

  raw    the general harness alone. The episode's directory holds the microscope frames and the tracker's label
         images of a window around the alarm, a table of the tracks and TASK.md (the same description of the movie,
         the error kinds and what counts, and the screen's alarm). The model has Codex's shell and image viewer and
         nothing of ours: it writes its own code to look, and repairs by editing the label images in place.
  skill  our harness packed as a skill for the general harness. The directory holds
         .agents/skills/cell-tracking-repair/SKILL.md (the system prompt and the tools' descriptions) and a command
         `./repair <tool> '<json>'` that reaches the same Env as the typed tools (same checks, same 16 calls); the
         pictures of a result are files the model opens with Codex's image viewer.

Each episode runs `codex exec` in its own directory, outside the repository, with its own CODEX_HOME (the user's
login and settings are not used). The reference annotation is not in the directory; every command of the session is
checked afterwards for a path outside it (trajectory["outside"]).

  python scripts/run/agentic_codex.py run --arm raw --cases <cases.json> --out <dir> --provider openrouter \\
      --model deepseek/deepseek-v4.1-flash-1017 --workers 4 --max-cost 4
  python scripts/run/agentic_codex.py run --arm skill ... --provider local_base --model qwen3.8-27b
"""
import argparse, csv, json, os, re, secrets, shutil, signal, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "run"))
import agentic_probe as P
from harness.agentic import loop, score as S
from harness.agentic.state import State
from harness.agentic.tools import Env

PYBIN = str(Path(sys.executable).parent)
RAW_COMMANDS = 40    # the raw arm's budget of shell commands, as TASK.md states it (not enforced; the episode's time limit is)
MARGIN = 30          # frames on each side of the case's frames that the raw arm gets (inspect_lineage looks as far)
_envs, _lock = {}, threading.Lock()


# ---------------------------------------------------------------- the skill arm: the tools behind a command

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        ent = _envs.get(q.get("token"))
        if ent is None:
            out = "unknown episode"
        else:
            env, ws, lk = ent
            with lk:
                if env.finished:
                    out = "the episode is finished: stop"
                else:
                    text, pics = env.call(q.get("tool", ""), q.get("args", "{}"))
                    names = []
                    for p in pics:
                        (ws / "obs").mkdir(exist_ok=True)
                        shutil.copy(p, ws / "obs" / Path(p).name)
                        names.append(f"obs/{Path(p).name}")
                    out = text + ("\nPictures of this result (open them with your image viewer), in order: " + ", ".join(names) if names else "")
        b = out.encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers()
        self.wfile.write(b)


CLIENT = r'''#!/usr/bin/env python3
"""./repair <tool> '<JSON arguments>'   (or: ./repair <tool> - with the JSON on stdin)"""
import json, sys, urllib.request
if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
    sys.exit(__doc__ + "\nThe tools and their arguments are in .agents/skills/cell-tracking-repair/SKILL.md")
args = sys.argv[2] if len(sys.argv) > 2 else "{}"
if args == "-":
    args = sys.stdin.read()
req = urllib.request.Request("http://127.0.0.1:%d/", json.dumps({"token": "%s", "tool": sys.argv[1], "args": args}).encode(),
                             {"Content-Type": "application/json"})
print(urllib.request.urlopen(req, timeout=900).read().decode())
'''

SKILL_HEAD = """---
name: cell-tracking-repair
description: Inspect and repair a flagged error of an automatic cell tracking in a microscopy movie, with the `./repair` command (pictures of any region and frame, motion numbers, a track's life, SAM2 masks, typed edits of the tracking).
---

# Cell tracking repair

"""

SKILL_CALL = """

## How the tools are called

Every tool is a call of the command `./repair` in the working directory:

    ./repair <tool> '<JSON object with the arguments>'

or via stdin (recommended when text contains quotes or apostrophes):

    ./repair <tool> - <<'EOF'
    {"key": "value"}
    EOF

for example `./repair inspect_frames '{"start_frame": 10, "end_frame": 17, "track_id": 5}'`. The command prints the
tool's result as text. When a result has pictures, they are saved as files under `obs/` and the last line of the
output lists them: open them with your image viewer to see them. The alarm you are to handle is in `ALARM.md`, and
`start.jpg` is the picture that belongs to it. Do not edit files to repair the tracking: it changes only through
`./repair apply_edit`. End with `./repair finish`, then stop. A tool call is one `./repair` call (finish does not count).

## The tools
"""


def skill_text(env):
    text = SKILL_HEAD + loop.system_prompt(env) + SKILL_CALL
    for t in loop.tools_of(env):
        f = t["function"]
        text += f"\n### {f['name']}\n\n{f['description']}\n\nArguments (JSON schema):\n\n```json\n{json.dumps(f['parameters'])}\n```\n"
    return text


def make_skill(case, env, ws, port):
    d = ws / ".agents" / "skills" / "cell-tracking-repair"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(skill_text(env))
    token = secrets.token_hex(8)
    (ws / "repair").write_text(CLIENT % (port, token))
    (ws / "repair").chmod(0o755)
    text, imgs = loop.first_message(env)
    p = env.save(imgs[0], "start_0")
    shutil.copy(p, ws / "start.jpg")
    (ws / "ALARM.md").write_text(text.replace("The picture shows", "The picture start.jpg shows") + "\n")
    with _lock:
        _envs[token] = (env, ws, threading.Lock())
    return token, ("An automatic screen has flagged a possible error in a cell tracking; the alarm is in ALARM.md. Handle it with the "
                   "cell-tracking-repair skill: read .agents/skills/cell-tracking-repair/SKILL.md first and follow it.")


# ---------------------------------------------------------------- the raw arm: files in, files out

RAW_FILES = """Files (this directory).
- frames/img_tNNNN.tif: the microscope images of frames {a} to {b} of the movie, a window around the flagged place \
(NNNN is the movie's own frame number).
- tracking/mask_tNNNN.tif: the tracking in the same frames, one 16-bit label image per frame: 0 is background, every \
other value is the number of the track that owns the pixel. The same number in two frames means the tracker says it is \
the same cell.
- tracks.csv: every mask of the window (track, frame, x, y of its centre, area in px) with the first and last frame of \
the track's whole life in the movie.{par}
- Positions are pixels of the original image, x to the right and y down. Boxes are [x0, y0, x1, y1].
- Tracks go on outside the window. Outside it a track automatically takes the number its cell carries in the window's \
first frame (for the frames before) or last frame (for the frames after), so you only edit the frames of the window.
- A new track needs a number that no track of the movie uses: numbers from {free} on are free."""

RAW_PAR = """
- tracking/parents.json: the divisions, {{"daughter track": mother track}}. A division is a link between tracks, not \
a number that goes on: the mother's track ends in the last frame of the undivided cell, each of the two cells it \
became is a track of its own from its first frame on, and parents.json names the mother as that track's parent."""

RAW_HOW = """How to work. You have a shell with Python 3 (numpy, scipy, scikit-image, tifffile, OpenCV as cv2, Pillow). \
Look at the images and at the tracking in whatever way you find useful (for example, render crops of several frames \
with the masks outlined and numbered, and look at them with your image viewer), find out what happened at the flagged \
place, and repair the tracking by editing the files in tracking/ in place: the label images (16-bit, same shape and \
names){par}. If the tracker is right, leave them as they are. When you are done, write result.json: \
{{"decision": "corrected" | "no_error" | "unresolved", "summary": "what happened to the flagged cells"}}, and stop. \
Work only with the files in this directory. Keep it short: you have at most {budget} shell commands in all (looking and \
editing together) and about fifteen minutes, and a clear case takes far fewer."""


def raw_task(env, lo, hi):
    """TASK.md: the system prompt's paragraphs on the movie, the errors and what counts as they are; the conventions and
    the way of working written for files instead of tools."""
    ps = loop.system_prompt(env).split("\n\n")
    head = {p.split(".")[0]: k for k, p in enumerate(ps)}
    div = env.s.divides
    ps[head["Conventions"]] = RAW_FILES.format(a=lo, b=hi, free=env.s.next_id, par=RAW_PAR.format() if div else "")
    ps[head["How to work"]] = RAW_HOW.format(par=" and tracking/parents.json" if div else "", budget=RAW_COMMANDS)
    last = [k for k, p in enumerate(ps) if p.startswith("Repair only")][0]
    ps[last] = ps[last].split(" End with finish.")[0]
    return "\n\n".join(ps) + "\n\nThe alarm.\n" + loop.proposal(env) + "\n"


def make_raw(case, env, ws):
    s = env.s
    lo, hi = max(0, case["frames"][0] - MARGIN), min(s.n - 1, case["frames"][1] + MARGIN)
    (ws / "frames").mkdir(); (ws / "tracking").mkdir()
    for f in range(lo, hi + 1):
        tifffile.imwrite(ws / "frames" / f"img_t{f:04d}.tif", s.image(f))
        tifffile.imwrite(ws / "tracking" / f"mask_t{f:04d}.tif", s.base(f).astype(np.uint16), compression="zlib")
    tr = s.tracks()
    with open(ws / "tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["track", "frame", "x", "y", "area", "track_first_frame", "track_last_frame"])
        for f in range(lo, hi + 1):
            for i, (cy, cx, ar) in sorted(s.fs[f].items()):
                w.writerow([i, f, round(cx, 1), round(cy, 1), int(ar), tr[i][0], tr[i][-1]])
    if s.divides:
        (ws / "tracking" / "parents.json").write_text(json.dumps({str(d): m for d, m in sorted(s.parent.items())}, indent=0))
    (ws / "TASK.md").write_text(raw_task(env, lo, hi))
    return (lo, hi), "Read TASK.md in this directory and do the task it describes."


class Edited:
    """The tracking the raw arm left, as harness.agentic.score reads a State: the window's label images from the
    directory, and outside the window every track under the number its cell has at the window's edge."""

    def __init__(self, s, ws, lo, hi):
        self.card, self.s, self.lo, self.hi = s.card, s, lo, hi
        self.notes, self.new = [], {}
        for f in range(lo, hi + 1):
            p = ws / "tracking" / f"mask_t{f:04d}.tif"
            try:
                a = np.asarray(tifffile.imread(p)).astype(np.int64)
            except Exception as ex:
                self.notes.append(f"frame {f}: unreadable ({type(ex).__name__}), the tracker's kept"); continue
            if a.shape != s.base(f).shape or a.min() < 0:
                self.notes.append(f"frame {f}: shape {a.shape} or values not a label image, the tracker's kept"); continue
            if not np.array_equal(a, s.base(f)):
                self.new[f] = a.astype(np.int32)
        self.maps = {}       # frame outside the window -> {old id: new id}
        for edge, step, rng in ((hi, 1, range(hi + 1, s.n)), (lo, -1, range(lo - 1, -1, -1))):
            if edge not in self.new:
                continue
            b, a = s.base(edge), self.new[edge]
            m = {}
            for i in s.fs[edge]:
                if i in s.fs.get(edge + step, {}):
                    v = a[b == i]
                    v = v[v > 0]
                    if v.size:
                        y = int(np.bincount(v).argmax())
                        if y != i:
                            m[i] = y
            for f in rng:
                here = {i: y for i, y in m.items() if i in s.fs[f]}
                here = {i: y for i, y in here.items() if y not in s.fs[f] or y in here}     # the number is free there
                if here:
                    self.maps[f] = here
        ids = {}             # frame -> ids, for the lives of the tracks
        for f in range(s.n):
            ids[f] = set(np.unique(self.new[f]).tolist()) - {0} if f in self.new else \
                {self.maps.get(f, {}).get(i, i) for i in s.fs[f]}
        span = {}
        for f in range(s.n):
            for i in ids[f]:
                span.setdefault(i, [f, f])[1] = f
        self.parent = {}
        if s.divides:
            try:
                par = {int(d): int(m) for d, m in json.loads((ws / "tracking" / "parents.json").read_text()).items()}
            except Exception as ex:
                self.notes.append(f"parents.json unreadable ({type(ex).__name__}), the tracker's kept")
                par = dict(s.parent)
            self.parent_changed = par != s.parent
            self.parent = {d: m for d, m in par.items() if d in span and m in span and span[m][1] < span[d][0]}

    def changed_frames(self):
        return sorted(set(self.new) | set(self.maps))

    def labels(self, f):
        if f in self.new:
            return self.new[f]
        a = self.s.base(f)
        m = self.maps.get(f)
        if not m:
            return a
        lut = np.arange(max(int(a.max()), max(m.values())) + 1, dtype=np.int32)
        for i, y in m.items():
            lut[i] = y
        return lut[a]


# ---------------------------------------------------------------- one episode

def key_usage():
    try:
        r = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {P.env_key()}"})
        return float(json.loads(urllib.request.urlopen(r, timeout=30).read())["data"]["usage"])
    except Exception:
        return None


def outside(rollout, ws):
    """Commands and viewed files of the session that name a path outside the episode's directory."""
    hits = []
    for l in rollout:
        p = l.get("payload") or {}
        if p.get("type") != "function_call":
            continue
        a = str(p.get("arguments"))
        for m in re.findall(r"(/mnt/[^\s\"'\\]+|/home/[^\s\"'\\]+|man_seg|man_track|[^a-z]GT[^a-z])", a):
            if str(ws) not in m and not m.startswith(PYBIN):
                hits.append(m[:120])
    return sorted(set(hits))


def episode(case, a, port, spent):
    d = a.out / case["id"]
    tj = d / "trajectory.json"
    if tj.exists():
        old = json.loads(tj.read_text())
        if old["status"] not in ("api_error",):
            return old
    with _lock:
        if a.max_cost and spent["start"] is not None:
            now = key_usage()
            if now is not None and now - spent["start"] >= a.max_cost:
                return None
    card = P.card_of(case["well"])
    found, res = P.base_of(case["well"])
    state = State(card)
    if d.exists():
        shutil.rmtree(d)
    env = Env(case, state, d, mode="agent", max_calls=a.max_calls, version=2)
    ws = a.ws / a.out.name / case["id"]
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    token = None
    if a.arm == "skill":
        token, prompt = make_skill(case, env, ws, port)
    else:
        (lo, hi), prompt = make_raw(case, env, ws)
    cmd = ["codex", "exec", "--skip-git-repo-check", "--json", "-s", "workspace-write", "-C", str(ws), "-m", a.model,
           "-c", f'model_provider="{a.provider}"']
    if a.arm == "skill":
        cmd += ["-c", "sandbox_workspace_write.network_access=true"]
    if a.effort:
        cmd += ["-c", f'model_reasoning_effort="{a.effort}"']
    cmd.append(prompt)
    envv = dict(os.environ, CODEX_HOME=str(a.codex_home), OPENROUTER_API_KEY=P.env_key() if a.provider == "openrouter" else "none",
                PATH=PYBIN + ":" + os.environ["PATH"])
    envv.pop("PYTHONPATH", None)
    t0 = time.time()
    status = "finished"
    with open(d / "codex.jsonl", "w") as out, open(d / "codex.err", "w") as err:
        pr = subprocess.Popen(cmd, stdout=out, stderr=err, env=envv, start_new_session=True, cwd=str(ws))
        try:
            rc = pr.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(pr.pid, signal.SIGKILL); pr.wait()
            rc, status = -9, "timeout"
    secs = round(time.time() - t0, 1)
    ev = []
    for l in (d / "codex.jsonl").read_text().splitlines():
        try:
            ev.append(json.loads(l))
        except ValueError:
            pass
    usage = {"in": 0, "out": 0, "cached": 0}
    for e in ev:
        if e.get("type") == "turn.completed":
            u = e.get("usage") or {}
            usage["in"] += u.get("input_tokens", 0); usage["out"] += u.get("output_tokens", 0); usage["cached"] += u.get("cached_input_tokens", 0)
    tid = next((e.get("thread_id") for e in ev if e.get("type") == "thread.started"), None)
    rollout = []
    if tid:
        for p in (a.codex_home / "sessions").rglob(f"*{tid}.jsonl"):
            shutil.copy(p, d / "rollout.jsonl")
            for l in p.read_text().splitlines():
                try:
                    rollout.append(json.loads(l))
                except ValueError:
                    pass
    tok = [(l.get("payload") or {}).get("info") for l in rollout if (l.get("payload") or {}).get("type") == "token_count"]
    tok = [t["total_token_usage"] for t in tok if t and t.get("total_token_usage")]
    if tok:       # the session's own running total: there also when the episode was cut off before its turn ended
        usage = {"in": tok[-1].get("input_tokens", 0), "out": tok[-1].get("output_tokens", 0), "cached": tok[-1].get("cached_input_tokens", 0)}
    fcalls = [(l.get("payload") or {}).get("name") for l in rollout if (l.get("payload") or {}).get("type") == "function_call"]
    errors = [e for e in ev if e.get("type") in ("error", "turn.failed")]
    traj = {"model": a.model, "mode": f"codex_{a.arm}", "provider": a.provider, "case": case, "seconds": secs, "usage": usage, "cost": 0.0,
            "codex_rc": rc, "codex_calls": {n: fcalls.count(n) for n in sorted(set(fcalls), key=str)}, "turns_model": sum(1 for l in rollout if (l.get("payload") or {}).get("type") == "function_call") ,
            "outside": outside(rollout, ws), "errors": [json.dumps(e)[:500] for e in errors][:5]}
    if not usage["in"]:
        status = "api_error"          # the model was never reached
    if a.arm == "skill":
        with _lock:
            _envs.pop(token, None)
        traj.update(finish=env.finished, calls=env.calls, version=state.version, tool_log=env.log,
                    edits=[l for c in state.commits for l in c["log"]])
        final = state
        if status == "finished" and not env.finished:
            status = "no_finish"
    else:
        final = Edited(state, ws, lo, hi)
        fin = None
        try:
            fin = json.loads((ws / "result.json").read_text())
        except Exception:
            if status == "finished":
                status = "no_finish"
        ch = final.changed_frames()
        traj.update(finish=fin, calls=len(fcalls), version=int(bool(ch) or bool(getattr(final, "parent_changed", False))), tool_log=[],
                    changed_frames=[f for f in ch if lo <= f <= hi], carried_frames=len([f for f in ch if not lo <= f <= hi]), notes=final.notes)
    traj["status"] = status
    if status != "api_error":
        try:
            sc = S.diff(found, res, final)
            ia = sc.pop("items_after")
            sc["targets"] = [dict(zip(("left", "of"), S.target_left(t, ia, found))) for t in case["targets"]]
            traj["score"] = sc
        except Exception as ex:
            traj["score_error"] = f"{type(ex).__name__}: {ex}"
    tj.write_text(json.dumps(traj, indent=1, default=str))
    if not a.keep_ws:
        shutil.rmtree(ws, ignore_errors=True)
    sc = traj.get("score") or {}
    print(f"{time.strftime('%H:%M:%S')} {case['id']} [{case['kind']}] {status} {(traj['finish'] or {}).get('decision')} calls {traj['calls']} "
          f"targets {sc.get('targets')} new {len(sc.get('introduced') or [])} in {usage['in'] / 1000:.0f}k out {usage['out'] / 1000:.1f}k {secs:.0f}s"
          + (f" OUTSIDE {traj['outside'][:3]}" if traj["outside"] else "") + (f" {traj.get('score_error')}" if traj.get("score_error") else ""), flush=True)
    return traj


def run(a):
    cases = json.loads(a.cases.read_text())
    cases = cases[: a.limit] if a.limit else cases
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    for w in {c["well"] for c in cases}:
        P.base_of(w)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    spent = {"start": key_usage() if a.provider == "openrouter" else None}
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda c: episode(c, a, srv.server_address[1], spent), cases))
    done = [r for r in res if r]
    cost = (key_usage() or 0) - spent["start"] if spent["start"] is not None else 0.0
    (a.out / "cost.json").write_text(json.dumps({"episodes": len(done), "key_usage_delta": cost, "time": time.strftime("%F %T")}))
    print(f"{len(done)} of {len(cases)} episodes; OpenRouter key usage +${cost:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--arm", choices=["raw", "skill"], required=True)
    p.add_argument("--cases", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True); p.add_argument("--provider", default="openrouter", help="a model_providers entry of the CODEX_HOME's config.toml")
    p.add_argument("--effort", default=""); p.add_argument("--workers", type=int, default=4); p.add_argument("--max-calls", type=int, default=16)
    p.add_argument("--timeout", type=int, default=1500, help="seconds per episode")
    p.add_argument("--max-cost", type=float, default=0, help="stop starting episodes once the OpenRouter key's usage has grown by this many $")
    p.add_argument("--codex-home", type=Path, default=ROOT / "work/agentic/v6/harness_cmp/codex_home")
    p.add_argument("--ws", type=Path, required=True, help="where the episodes' directories are made (outside the repository)")
    p.add_argument("--keep-ws", action="store_true"); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.codex_home = a.codex_home.resolve(); a.ws = a.ws.resolve(); a.out = a.out.resolve()
    run(a)
