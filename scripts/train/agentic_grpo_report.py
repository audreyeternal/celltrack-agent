"""Progress of a multi-turn GRPO run in the harness (harness/agentic/grpo.py) from its rollouts: in order of finishing,
per block of rollouts the mean reward, the share with the target removed, with no new error, ended with finish, and
the evidence calls and turns per rollout.

  python scripts/train/agentic_grpo_report.py --dir output/train/agentic_grpo1_4b/roll [--block 64]
"""
import argparse, json, statistics as st
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--block", type=int, default=64)
    a = ap.parse_args()
    ps = sorted(a.dir.glob("*/trajectory.json"), key=lambda p: p.stat().st_mtime)
    ts = [json.loads(p.read_text()) for p in ps]
    print(f"{len(ts)} rollouts in {a.dir}")
    print(f"{'rollouts':>10s} {'reward':>7s} {'target':>7s} {'no new':>7s} {'finish':>7s} {'calls':>6s} {'turns':>6s}  status")
    for k in range(0, len(ts), a.block):
        b = ts[k: k + a.block]
        parts = [t.get("reward_parts") or {} for t in b]
        print(f"{k:4d}-{k + len(b) - 1:<5d} {st.mean(t.get('reward', 0) for t in b):7.2f} "
              f"{sum(1 for p in parts if p.get('clean')) / len(b):7.0%} {sum(1 for p in parts if p.get('new') == 0) / len(b):7.0%} "
              f"{sum(1 for t in b if t['status'] == 'finished') / len(b):7.0%} {st.mean(p.get('evidence_calls', 0) for p in parts):6.1f} "
              f"{st.mean(len(t['turns']) for t in b):6.1f}  {dict(Counter(t['status'] for t in b))}")


if __name__ == "__main__":
    main()
