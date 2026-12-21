"""Events from the alarm queue, and the model's answers to them (harness.events, harness.chain, harness.eval.sample).

  select  group alarms into events, count reference differences in each event's window, and draw a sample
          of events with and without differences
  run     ask the model for every sampled event (results.jsonl); scripts/run/compose.py puts the answers together
          and scores them

  python scripts/run/event_run.py select --out work/runs/<well>_events_<name> --rule alarm --n-control 10 --n-changed 9999
  python scripts/run/event_run.py reselect --out <new dir> --from <old dir> --rule track   # same places, new windows
  python scripts/run/event_run.py run --out work/runs/<run dir>

Every command takes --card cards/<collection>/<name>.yaml and --policy policies/<name>.yaml (default: policies/default.yaml).
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.chain import run  # noqa: E402
from harness.eval.sample import select, reselect  # noqa: E402
from harness import config as cfg  # noqa: E402


def main():
    cfg.use_argv()
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["select", "reselect", "run"])
    p.add_argument("--budget", type=float, default=1e9, help="run: stop starting events once this much $ is spent in the run dir")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--rule", choices=["dist", "track", "alarm", "pair"], default="dist")
    p.add_argument("--from", dest="src", type=Path)
    p.add_argument("--only", nargs="*", default=[], help="run only these event ids")
    p.add_argument("--max-cont", type=int, default=None, help="continuation windows per side (default: policy; unset there = no limit)")
    p.add_argument("--max-views", type=int, default=None, help="view_frame calls per window, 0 = no tool (default: policy)")
    p.add_argument("--output-budget", type=int, default=None)
    p.add_argument("--max-cost", type=float, default=None, help="$ per event before no more continuations are opened (default: policy)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-control", type=int, default=10)
    p.add_argument("--n-changed", type=int, default=10)
    a = p.parse_args()
    {"select": select, "reselect": reselect, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
