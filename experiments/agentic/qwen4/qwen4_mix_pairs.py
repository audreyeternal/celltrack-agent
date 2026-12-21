"""Merge two DPO preference pair sets into one: pairs sampled with thinking off (--off)
and pairs sampled with thinking low (--think), for mixed-mode DPO training. The thinking-low pairs alone
miss some hard cases (cut or over length limit) and easy cases (every sample clean), which the thinking-off pairs supply.

Every row gets chat_template_kwargs (off-mode rows: {"enable_thinking": false, "reasoning_effort": null}, which
encodes exactly as the row without the field does). A case that is a validation case of either set is a validation
case here, with all its pairs. meta.jsonl has a "set" field and keeps the order train.jsonl then val.jsonl has.
Both files are shuffled and start with a thinking-low row: the trainer reads a file in blocks (datasets' json reader)
and takes the type of chat_template_kwargs from the first one. A first block of thinking-off rows alone gave
"Couldn't cast array of type struct<enable_thinking: bool, reasoning_effort: string>" on the validation file, which
was written in the order of the two sets (2026-12-11, 19:33).

  python experiments/agentic/qwen4/qwen4_mix_pairs.py --off <dir> --think <dir> --out <dir> [--seed 5]
"""
import argparse, json, random
from collections import Counter
from pathlib import Path


def load(d, name):
    meta = [json.loads(l) for l in open(d / "meta.jsonl")]
    rows = {s: open(d / f"{s}.jsonl").readlines() for s in ("train", "val")}
    out, k = [], Counter()
    for m in meta:                      # meta keeps each split's row order
        out.append((dict(m, set=name), rows[m["split"]][k[m["split"]]])); k[m["split"]] += 1
    assert all(k[s] == len(rows[s]) for s in rows), (d, dict(k))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", type=Path, required=True); ap.add_argument("--think", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    items = load(a.off, "off") + load(a.think, "think")
    val_cases = {m["case"] for m, _ in items if m["split"] == "val"}
    out = {"train": [], "val": []}
    for m, line in items:
        row = json.loads(line)
        if m["set"] == "off":
            assert "chat_template_kwargs" not in row
            row["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": None}
        else:
            assert row["chat_template_kwargs"]["enable_thinking"]
        s = "val" if m["case"] in val_cases else "train"
        out[s].append((dict(m, split=s), json.dumps(row, ensure_ascii=False) + "\n"))
    for s in ("train", "val"):          # both kinds of row must be in the first block the trainer reads (see the docstring)
        random.Random(a.seed).shuffle(out[s])
        k = next(k for k, (m, _) in enumerate(out[s]) if m["set"] == "think")
        out[s].insert(0, out[s].pop(k))
    a.out.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val"):
        open(a.out / f"{s}.jsonl", "w").writelines(l for _, l in out[s])
    open(a.out / "meta.jsonl", "w").writelines(json.dumps(m) + "\n" for s in ("train", "val") for m, _ in out[s])
    c = Counter((m["split"], m["set"], "runaway" if m["pair"] == "runaway" else "ordinary") for s in out for m, _ in out[s])
    print({" ".join(k): v for k, v in sorted(c.items())})
    print(f"{len(out['train']) + len(out['val'])} pairs ({len(out['val'])} val, {len(val_cases)} validation cases) -> {a.out}; "
          f"train: off {sum(1 for m, _ in out['train'] if m['set'] == 'off')}, think {sum(1 for m, _ in out['train'] if m['set'] == 'think')}")
