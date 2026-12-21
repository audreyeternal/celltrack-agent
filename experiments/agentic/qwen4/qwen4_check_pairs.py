"""Before a DPO run of Qwen4 on pairs with thinking: encode the pairs as ms-swift will (template qwen4_moe,
the launcher's --enable_thinking false, the rows' own chat_template_kwargs) and report sequence lengths,
effort prompts, reasoning token shares, and truncated rejected trajectories (agentic_pairs.py --cut-rejected).

  python experiments/agentic/qwen4/qwen4_check_pairs.py <pairs_dir> [--model models/qwen4-dpo] [--max-length 32000] [--limit N]

A row whose chat_template_kwargs do not turn thinking on is checked against the effort "off" (a set that mixes pairs
sampled with and without thinking, 2026-12-11).
Fails (exit 1) when a side does not start with the effort line, has an assistant turn without a <think> block, or when
more than a fifth of the pairs are longer than --max-length (ms-swift deletes those rows).
"""
import argparse, importlib.util, json, os, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LINE = "Reasoning effort is set to {}."
_t = {}


def template(model_path):
    if not _t:
        import torch
        from swift.model import get_processor
        from swift.template import get_template
        proc = get_processor(str(model_path), model_type="qwen4_moe")
        t = get_template(proc, template_type="qwen4_moe", loss_scale="default", max_length=10 ** 6, enable_thinking=False)
        t.set_mode("rlhf")
        spec = importlib.util.spec_from_file_location("split_cut", ROOT / "scripts/train/dpo_qwen4_split_cut.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
        ids = (tok.tokenize_segment("</think>", allow_special=True)[0], tok.tokenize_segment("<|im_end|>", allow_special=True)[0])
        _t.update(t=t, tok=tok, mask_cut=m.mask_cut, ids=ids, torch=torch)
    return _t


def one(job):
    k, line, effort, model_path = job
    T = template(model_path)
    row = json.loads(line)
    think = bool((row.get("chat_template_kwargs") or {}).get("enable_thinking"))
    effort = effort if think else "off"       # a row without the field, or with thinking off, is rendered at "off" (mixed sets)
    enc = T["t"].encode(row)
    out = {"k": k, "off": not think}
    for side in ("chosen", "rejected"):
        ids, labels = enc[f"{side}_input_ids"], enc[f"{side}_labels"]
        text = T["tok"].decode(ids)
        turns = text.split("<|im_start|>assistant\n")[1:]
        lab = T["torch"].tensor([labels])
        _, cut = T["mask_cut"](lab, *T["ids"])
        out[side] = {"tokens": len(ids), "trained": sum(1 for l in labels if l != -100), "turns": len(turns), "cut": bool(cut),
                     "line": text.startswith("<|im_start|>system\n" + LINE.format(effort)),
                     "blocks": sum(1 for x in turns if x.startswith("<think>")),
                     "empty": sum(1 for x in turns if x.startswith("<think></think>"))}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path); ap.add_argument("--model", type=Path, default=ROOT / "models/qwen4-dpo")
    ap.add_argument("--max-length", type=int, default=32000)
    ap.add_argument("--effort", default="low"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    lines = [l for f in ("train.jsonl", "val.jsonl") for l in open(a.dir / f)]
    lines = lines[: a.limit] if a.limit else lines
    with Pool(int(os.environ.get("CHECK_PROCS", 16))) as pool:
        res = pool.map(one, [(k, l, a.effort, a.model) for k, l in enumerate(lines)], chunksize=4)
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    bad = []
    for side in ("chosen", "rejected"):
        xs = [r[side] for r in res]
        n = [x["tokens"] for x in xs]; tr = [x["trained"] for x in xs]
        print(f"{side}: tokens median {q(n, .5)} p90 {q(n, .9)} max {max(n)}; trained median {q(tr, .5)} p90 {q(tr, .9)} max {max(tr)}; "
              f"turns {sum(x['turns'] for x in xs)}, with a <think> block {sum(x['blocks'] for x in xs)}, empty blocks {sum(x['empty'] for x in xs)}; "
              f"cut at a runaway turn {sum(x['cut'] for x in xs)}")
        if not all(x["line"] for x in xs):
            bad.append(f"{side}: {sum(1 for x in xs if not x['line'])} rows without the effort line")
        if any(x["blocks"] != x["turns"] for x in xs):
            bad.append(f"{side}: {sum(1 for x in xs if x['blocks'] != x['turns'])} rows with a turn that has no <think> block")
    if any(r["chosen"]["cut"] for r in res):
        bad.append(f"{sum(r['chosen']['cut'] for r in res)} chosen sides end in a cut turn")
    if any(r["off"] for r in res):
        print(f"rows rendered with thinking off: {sum(r['off'] for r in res)} of {len(res)} (their effort line is 'off', their <think> blocks empty)")
    over = sum(1 for r in res if max(r["chosen"]["tokens"], r["rejected"]["tokens"]) > a.max_length)
    print(f"{len(res)} pairs; a side over {a.max_length} tokens (deleted by ms-swift): {over}")
    if over > len(res) / 5:
        bad.append(f"{over} of {len(res)} pairs over {a.max_length} tokens")
    print("FAILED: " + "; ".join(bad) if bad else "pairs ok")
    sys.exit(1 if bad else 0)
