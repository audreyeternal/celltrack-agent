"""Tool-use trajectories from a teacher that knows the answer (privileged demonstration): an API model gets a
training window, the tools of harness.agent and, hidden in its system message, the answer read off the reference
(harness.eval.teach). It investigates as if it did not know it, calls the tools where the evidence is, and writes
the answer with a note of evidence per cell. Kept only when its final cells and spurious masks equal the reference
answer; the answer's boxes are put back from the reference. Output: ms-swift agent rows for SFT.

  python scripts/train/agent_teach.py select --wells 08_C4z 04_G8z ... --n 40 --out work/train/agent_teach10
  python scripts/train/agent_teach.py run --out work/train/agent_teach10 --model openai/gpt-6.1-terra --budget 5 [--limit 3]
  python scripts/train/agent_teach.py build --out work/train/agent_teach10    -> sft.jsonl
"""
import argparse, json, os, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import config as cfg
from harness.agent import TOOLS, Window, loop, with_tools
from harness.model import last_json

SYSTEM = """You are recording a worked example for training a junior annotator of cell tracking. The verified answer \
for this window, from a hand-corrected tracking, is:

{answer}

Investigate the window as an annotator who does NOT know this answer would: decide which cells need evidence beyond \
the images shown, and call the tools to get it: look() at frames beyond the window edge where a track starts or ends \
or a cell leaves the window open, zoom() where an outline may hide a second cell, a missed cell or debris, track() \
where you need to know where a track goes. Use between 1 and {nv} tool calls, all of them in your first turn if you \
can. Before the calls, write one or two sentences of what you want to check and why.

Then give the final JSON. Its "cells" and "spurious" must be exactly the verified ones above (same masks strings, same \
order, same spurious masks and frames); leave out "boxes". For each cell write "note": the visual evidence that \
decides it (which frames, what is seen there, how motion and the tools' images support it), and "confidence": how \
clear that evidence is (0.5 = could go either way, 0.95 = unmistakable); the same for each spurious mask; "reason": \
two or three sentences on the window as a whole. When the verified answer is empty, say what you checked and why the \
tracker is right. Never mention a verified answer, a reference, or that you were told anything: write as someone who \
found it out from the images."""


def select(a):
    rng = random.Random(a.seed)
    out = a.out / "sample.jsonl"
    rows = []
    seen = {(json.loads(l)["well"], json.loads(l)["event_id"]) for f in a.exclude for l in open(f)}
    for w in a.wells:
        rs = [json.loads(l) for l in open(a.src / w / "train.jsonl")]
        rs = [r for r in rs if not r["step"] and not r["discarded"] and r["n_images"] <= a.max_images and (w, r["event_id"]) not in seen]
        changed = [r for r in rs if r["n_cells"] or r["n_spurious"]]
        quiet = [r for r in rs if not (r["n_cells"] or r["n_spurious"])]
        rng.shuffle(changed); rng.shuffle(quiet)
        nq = round(a.n * a.quiet)
        pick = changed[: a.n - min(nq, len(quiet))] + quiet[:nq]
        print(f"{w}: {len(rs)} root windows ({len(changed)} with changes); picked {len(pick)}")
        rows += [dict(r, well=w) for r in pick]
    a.out.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} windows -> {out}")


def strip_boxes(ans):
    return {"cells": [{k: v for k, v in c.items() if k in ("masks",)} for c in ans.get("cells") or []],
            "spurious": [{k: v for k, v in s.items() if k in ("mask", "frames")} for s in ans.get("spurious") or []]}


def merge(teacher, oracle):
    """The teacher's notes and confidences on the reference's cells; None if the cells or spurious masks differ."""
    tc, oc = teacher.get("cells") or [], oracle.get("cells") or []
    ts, os_ = teacher.get("spurious") or [], oracle.get("spurious") or []
    if [str(c.get("masks", "")).split() for c in tc] != [str(c["masks"]).split() for c in oc]:
        return None
    if [(s.get("mask"), sorted(s.get("frames") or [])) for s in ts] != [(s["mask"], sorted(s["frames"])) for s in os_]:
        return None
    cells = []
    for t, o in zip(tc, oc):
        c = {"masks": o["masks"]}
        if o.get("boxes"):
            c["boxes"] = o["boxes"]
        c["confidence"] = float(t.get("confidence", 0.9))
        c["note"] = str(t.get("note", "")).strip()
        cells.append(c)
    spur = [{"mask": o["mask"], "frames": o["frames"], "confidence": float(t.get("confidence", 0.9)),
             **({"note": str(t["note"]).strip()} if t.get("note") else {})} for t, o in zip(ts, os_)]
    return {"cells": cells, "spurious": spur, "reason": str(teacher.get("reason", "")).strip()}


LEAK = re.compile(r"verified|reference|ground truth|was told|given answer|the answer (is|says)|hand-corrected|curated", re.I)


def run(a):
    from openai import OpenAI
    for line in (ROOT / ".env").read_text().splitlines():  # KEY=value lines, as `source .env` reads them
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip('"'))
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPEN_ROUTER_API_KEY"], timeout=600, max_retries=2)
    rows = [json.loads(l) for l in open(a.out / "sample.jsonl")]
    res_path = a.out / "traj.jsonl"
    done = {json.loads(l)["event_id"] + json.loads(l)["well"] for l in open(res_path)} if res_path.exists() else set()
    todo = [r for r in rows if r["event_id"] + r["well"] not in done][: a.limit or None]
    spent = [sum(json.loads(l)["cost"] for l in open(res_path)) if res_path.exists() else 0.0]
    lock = threading.Lock()
    extra = {"reasoning": {"effort": a.effort}, "usage": {"include": True}}

    def one(r):
        with lock:
            if spent[0] >= a.budget:
                return None
        cfg.use(ROOT / r["card"], ROOT / "policies/qwen38_sft.yaml")
        e = {"id": r["event_id"], "t": r["t"], "frames": r["frames"], "crop": r["crop"],
             "focus": [int(k) for k, v in json.loads(r["letter"]).items() if v in r["focus_letters"]]}
        win = Window(e, json.loads(r["letter"]))
        text = with_tools(r["messages"][0]["content"].replace("<image>", "").rstrip(), e, a.max_calls)
        oracle = json.loads(r["messages"][1]["content"])
        idir = a.out / "images" / r["well"] / r["event_id"]
        idir.mkdir(parents=True, exist_ok=True)
        k = [0]
        def save(img):
            p = idir / f"tool_{k[0]:02d}.png"; k[0] += 1
            cv2.imwrite(str(p), img); return str(p.resolve())
        images = r["images"] if isinstance(r["images"], list) else eval(r["images"])
        try:
            out = loop(client, a.model, text, images, win, max_calls=a.max_calls, extra_body=extra, temperature=1.0,
                       max_tokens=a.max_tokens, system=SYSTEM.format(answer=json.dumps(strip_boxes(oracle)), nv=a.max_calls),
                       save_image=save)
        except Exception as ex:
            print(f"{r['well']} {r['event_id']}: failed {ex!r}", flush=True)
            return None
        ans = last_json(out["final"]) or {}
        merged = merge(ans, oracle)
        leak = bool(LEAK.search(" ".join(m["content"] for m in out["messages"] if m["role"] == "assistant")))
        rec = {"well": r["well"], "event_id": r["event_id"], "card": r["card"], "t": r["t"], "frames": r["frames"], "crop": r["crop"],
               "letter": r["letter"], "focus_letters": r["focus_letters"], "group": r["group"], "prompt": text,
               "images": images, "tool_images": out["tool_images"], "messages": out["messages"], "final": out["final"],
               "oracle": oracle, "merged": merged, "ok": merged is not None and not leak, "leak": leak,
               "calls": out["calls"], "usage": out["usage"], "cost": out["cost"]}
        with lock:
            spent[0] += out["cost"]
        return rec

    with ThreadPoolExecutor(a.workers) as ex, open(res_path, "a") as fh:
        for rec in ex.map(one, todo):
            if rec is None:
                continue
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            tools = [json.loads(m["content"])["name"] for m in rec["messages"] if m["role"] == "tool_call"]
            print(f"{rec['well']} {rec['event_id']} ({rec['group']}): ok={rec['ok']} leak={rec['leak']} calls={tools} "
                  f"${rec['cost']:.4f} in={rec['usage']['in']} cached={rec['usage']['cached']} out={rec['usage']['out']}  total ${spent[0]:.2f}", flush=True)


def build(a):
    """ms-swift agent rows: the prompt, the teacher's turns (text, tool calls, tool responses with images) and the
    final answer with the reference's cells, the teacher's notes and confidences."""
    recs = [json.loads(l) for l in open(a.out / "traj.jsonl")]
    out = []
    for r in recs:
        if not r["ok"]:
            continue
        msgs = [{"role": "user", "content": r["prompt"] + "<image>" * len(r["images"])}]
        for m in r["messages"][:-1]:
            msgs.append(m)
        msgs.append({"role": "assistant", "content": json.dumps(r["merged"])})
        out.append({"messages": msgs, "images": list(r["images"]) + list(r["tool_images"]), "tools": json.dumps(TOOLS),
                    "event_id": r["event_id"], "well": r["well"], "card": r["card"], "t": r["t"], "frames": r["frames"],
                    "crop": r["crop"], "letter": r["letter"], "focus_letters": r["focus_letters"], "group": r["group"],
                    "n_images": len(r["images"]) + len(r["tool_images"])})
    with open(a.out / "sft.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} of {len(recs)} trajectories kept -> {a.out / 'sft.jsonl'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("select", "run", "build"))
    p.add_argument("--out", type=Path, default=ROOT / "work/train/agent_teach10")
    p.add_argument("--wells", nargs="*", default=["08_C4z", "04_G8z", "02_F2z", "08_D7c", "17_C8c"])
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--src", type=Path, default=ROOT / "work/train/teach_chain_ce10", help="per-well oracle chains (scripts/train/teach_chain.py) to draw windows from")
    p.add_argument("--seed", type=int, default=20261103)
    p.add_argument("--exclude", type=Path, nargs="*", default=[], help="sample.jsonl files whose windows are not drawn again")
    p.add_argument("--quiet", type=float, default=0.25, help="share of windows where the answer is empty")
    p.add_argument("--max-images", type=int, default=13)
    p.add_argument("--model", default="openai/gpt-6.1-terra")
    p.add_argument("--effort", default="low")
    p.add_argument("--max-calls", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--budget", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    {"select": select, "run": run, "build": build}[a.cmd](a)
