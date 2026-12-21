"""Rows for multi-turn GRPO in the agentic harness (harness/agentic/grpo.py) (2026-11-25): per case the episode's start
as the student sees it at evaluation (harness v2, agent mode, flagged tracks' lineage in the first message): system
prompt, first user turn with its picture, the v2 tool schemas, and the case as JSON for the scheduler.

  python scripts/train/agentic_grpo_data.py --cases work/agentic/train1/cases_rl1.json --out work/agentic/grpo1 [--limit N]
"""
import argparse, json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import config as cfg
from harness.agentic import loop
from harness.agentic.state import State
from harness.agentic.tools import Env, schemas_for

_cards = {}


def row(case, out):
    if case["well"] not in _cards:
        _cards[case["well"]] = cfg.Card(cfg.find_card(case["well"]))
    env = Env(case, State(_cards[case["well"]]), out / "start" / case["id"], mode="agent", max_calls=16, version=2)
    env.inline = True
    text, imgs = loop.first_message(env)
    paths = [env.save(im, f"start_{k}") for k, im in enumerate(imgs)]
    return {"messages": [{"role": "system", "content": loop.system_prompt(env)},
                         {"role": "user", "content": text + "<image>" * len(paths)}],
            "images": [str(Path(p).resolve()) for p in paths],
            "tools": json.dumps(schemas_for(_cards[case["well"]]), ensure_ascii=False),
            "case": json.dumps(case)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    cases = json.loads(a.cases.read_text())
    random.Random(a.seed).shuffle(cases)
    cases = cases[: a.limit] if a.limit else cases
    for w in {c["well"] for c in cases}:          # cards first, so that the threads only read them
        _cards[w] = cfg.Card(cfg.find_card(w))
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(lambda c: row(c, a.out), cases))
    with open(a.out / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {a.out / 'train.jsonl'}")


if __name__ == "__main__":
    main()
