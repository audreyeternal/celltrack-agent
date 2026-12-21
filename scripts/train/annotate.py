"""Human tool-use trajectories (harness.annotate): pick windows to annotate, and serve the annotation page.

  python scripts/train/annotate.py pick --n 3 --out work/train/human_traj/pilot/queue.jsonl [--seed 0]
      root windows with a change in the reference answer, from the 10 training wells' track-level rows
      (work/train/teach_chain_ce10/<well>/train.jsonl), spread over the wells; never a test well
  python scripts/train/annotate.py serve --queue work/train/human_traj/pilot/queue.jsonl \
      [--out work/train/human_traj/pilot] [--port 8765] [--sam-device cuda:0]

A queue is a jsonl of {"well", "event_id"} (optionally "rows": the train.jsonl to take the row from): any later
selection of hard windows writes the same format. Run serve in an environment with SAM2 installed, and
forward the port (VS Code forwards it by itself).
"""
import argparse, json, os, random, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TRAIN = ["08_C4z", "04_G8z", "02_F2z", "08_D7c", "17_C8c", "03_F2c", "08_A7c", "08_H4c", "09_A1c", "02_F8c"]
TEST = {"01_A1c", "01_A2c", "01_A3c"}
ROWS = ROOT / "work" / "train" / "teach_chain_ce10"
POLICY = ROOT / "output" / "logs" / "nov06" / "qwen38_sft_track_ep10.yaml"   # the policy track10's rows were built with


def pick(a):
    rng = random.Random(a.seed)
    pools = {}
    for w in a.wells:
        if w in TEST:
            sys.exit(f"{w} is a test well")
        rs = [json.loads(l) for l in open(ROWS / w / "train.jsonl")]
        rs = [r for r in rs if r["step"] == 0 and not r["discarded"] and r["group"] == "changed" and r["n_images"] <= a.max_images]
        rng.shuffle(rs)
        pools[w] = rs
    out, k = [], 0
    while len(out) < a.n and any(pools.values()):
        w = a.wells[k % len(a.wells)]
        if pools[w]:
            out.append({"well": w, "event_id": pools[w].pop()["event_id"]})
        k += 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(q) + "\n" for q in out))
    print(f"{len(out)} windows -> {a.out}")


def free_gpu():
    """The GPU with the most free memory (nvidia-smi), or cpu."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout
        i, free = max((tuple(map(int, l.split(","))) for l in q.strip().splitlines()), key=lambda p: p[1])
        return f"cuda:{i}" if free > 4000 else "cpu"
    except Exception:
        return "cpu"


def serve(a):
    os.environ["HARNESS_SAM_DEVICE"] = a.sam_device or free_gpu()
    print("SAM2 on", os.environ["HARNESS_SAM_DEVICE"], flush=True)
    from harness.annotate.server import serve as run
    run(a.queue, a.out or a.queue.parent, a.policy.resolve(), a.port, a.host)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pick")
    s.add_argument("--wells", nargs="+", default=TRAIN)
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--max-images", type=int, default=15)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("serve")
    s.add_argument("--queue", type=Path, required=True)
    s.add_argument("--out", type=Path)
    s.add_argument("--policy", type=Path, default=POLICY)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--sam-device")
    a = p.parse_args()
    {"pick": pick, "serve": serve}[a.cmd](a)
