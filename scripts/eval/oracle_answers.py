"""The reference's own answers (harness.eval.teach) to the events of a sample, as a run: the upper bound of the
grammar on that event set. Compose and score them like any run (scripts/run/compose.py --runs <out>).

  python scripts/eval/oracle_answers.py --card cards/complexeye/01_A1c.yaml --policy <policy> \
      --sample work/runs/01_A1c_events_alarm10w25/sample.json --out work/runs/01_A1c_events_alarm10w25_oracle
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness import config as cfg  # noqa: E402
cfg.use_argv()
from harness.eval.teach import oracle_rows  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--sample", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
events = json.loads(a.sample.read_text())
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "sample.json").write_text(json.dumps(events))
rows = oracle_rows(events)
(a.out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "answers ->", a.out / "results.jsonl")
