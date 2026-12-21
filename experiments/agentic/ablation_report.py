"""Numbers of the harness ablations (2026-12-03), counted as experiments/agentic/paper_numbers.py counts them: targets
removed, clean cases (all targets gone, no introduced error), introduced errors, tool calls, seconds, input tokens,
rejected apply_edit calls. The cases are subsets of the pooled 350 (214 dividing test cases, 136 B. subtilis cases).

  tools   the tool ablation (experiments/agentic/ablation_tools.sh): on the 98 cases of work/agentic/v6/ablation: each variant against `full` of
          the same model (the stored paper run on those cases while `full` has not run), with
          the paired count of clean cases (only the variant clean : only full clean) and an exact sign test, then
          the clean cases of each variant by the error kind of the case
  codex   the general coding harness (scripts/run/agentic_codex.py) on the 40-case subset, against the stored runs of
          the same model in our harness on the same cases

  python experiments/agentic/ablation_report.py tools [--model dpo] [--json out.json]
  python experiments/agentic/ablation_report.py codex [--json out.json]
"""
import argparse, json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "work/agentic/v6"
ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["tools", "codex"])
ap.add_argument("--model", default="dpo")
ap.add_argument("--json", type=Path)
a = ap.parse_args()
VARS = ["full", "none", "no_run_sam", "no_inspect_frames", "no_zoom_in", "no_inspect_motion", "no_inspect_lineage", "no_prefetch", "no_report"]
STORED = {"dpo": "agent_dpo_low_keep", "base": "base_low_keep"}


def load(d, ids):
    out = {}
    for f in Path(d).glob("*/trajectory.json"):
        t = json.loads(f.read_text())
        if t["case"]["id"] in ids and t.get("score") and t.get("status") in ("finished", "no_finish", "max_turns", "timeout"):
            out[t["case"]["id"]] = t
    return out


def clean(t):
    sc = t["score"]
    return sum(x["left"] for x in sc["targets"]) == 0 and not sc["introduced"]


def stats(ep, ids):
    o = dict(n=0, T=0, rem=0, clean=0, new=0, sec=0.0, calls=0, tin=0, edits=0, rej=0, nofin=0, ctrl=0, ctrl_ok=0)
    for i in ids:
        t = ep.get(i)
        if t is None:
            continue
        sc = t["score"]
        o["n"] += 1; o["T"] += len(sc["targets"]); o["rem"] += sum(1 for x in sc["targets"] if x["left"] == 0)
        o["clean"] += clean(t); o["new"] += len(sc["introduced"]); o["sec"] += t["seconds"]; o["calls"] += t["calls"]
        o["tin"] += (t.get("usage") or {}).get("in", 0); o["nofin"] += t["status"] != "finished"
        if not sc["targets"]:
            o["ctrl"] += 1; o["ctrl_ok"] += not t.get("version")
        for e in t.get("tool_log") or []:
            if e["name"] == "apply_edit":
                o["edits"] += 1; o["rej"] += e["status"] != "ok"
    return o


def sign(b, c):
    n = b + c
    return 1.0 if not n else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def row(name, o, pair=""):
    n = max(o["n"], 1)
    return (f"| {name} | {o['n']} | {o['rem']}/{o['T']} ({100 * o['rem'] / max(o['T'], 1):.1f}%) | {o['clean']} ({100 * o['clean'] / n:.1f}%) | {o['new']} | "
            f"{o['ctrl_ok']}/{o['ctrl']} | {o['calls'] / n:.2f} | {o['tin'] / n / 1000:.0f}k | {o['sec'] / n:.0f} | "
            f"{100 * o['rej'] / max(o['edits'], 1):.1f}% | {o['nofin']} | {pair} |")


HEAD = ("| run | cases | targets removed | clean cases | introduced | controls untouched | calls | input | seconds | edits rejected | not finished | clean, paired vs reference |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
out = {}
if a.what == "tools":
    cs = json.loads((V / "ablation/cases.json").read_text())
    sets = {s: {c["id"] for c in cs if c["set"] == s} for s in ("test", "ood_bsub")}
    runs = {v: {s: load(V / "ablation" / f"{a.model}_{v}", sets[s]) for s in sets} for v in VARS}
    runs["stored paper run"] = {s: load(V / s / STORED[a.model], sets[s]) for s in sets}
    for g, ss in [("pooled", ["test", "ood_bsub"]), ("in-distribution", ["test"]), ("B. subtilis", ["ood_bsub"])]:
        print(f"\n### {a.model}: {g}\n\n{HEAD}")
        ref = {(s, i): t for s in ss for i, t in (runs["full"][s] or runs["stored paper run"][s]).items()}
        for v, r in runs.items():
            ep = {(s, i): t for s in ss for i, t in r[s].items()}
            if not ep:
                continue
            both = [k for k in ep if k in ref]
            b = sum(1 for k in both if clean(ep[k]) and not clean(ref[k])); c = sum(1 for k in both if clean(ref[k]) and not clean(ep[k]))
            o = stats(ep, list(ep))
            out[f"{g}:{v}"] = dict(o, only_variant=b, only_full=c, p=sign(b, c))
            print(row(v, o, "" if v == "full" else f"{b}:{c} (p {sign(b, c):.3f}, n {len(both)})"))
    kinds = sorted({c["kind"] for c in cs})
    have = [v for v in runs if any(runs[v][s] for s in sets)]
    print(f"\n### {a.model}: clean cases by error kind of the case\n\n| run | " + " | ".join(kinds) + " |\n|" + " --- |" * (len(kinds) + 1))
    for v in have:
        ep = {i: t for s in sets for i, t in runs[v][s].items()}
        cell = []
        for k in kinds:
            ids = [c["id"] for c in cs if c["kind"] == k and c["id"] in ep]
            cell.append(f"{sum(clean(ep[i]) for i in ids)}/{len(ids)}")
        print(f"| {v} | " + " | ".join(cell) + " |")
else:
    cases = json.loads((V / "harness_cmp/cases.json").read_text())
    ids = {c["id"] for c in cases}
    dirs = sorted(p.parent for p in (V / "harness_cmp").glob("*/run.json") if not p.parent.name.startswith("smoke"))
    for model, stored in [("ds41f", "ds41f"), ("sol62", "sol62"), ("base", "base_low_keep"), ("dpo", "agent_dpo_low_keep")]:
        mine = [d for d in dirs if d.name.startswith(model + "_")]
        if not mine:
            continue
        ref = {}
        for s in ("test", "ood_bsub"):
            ref.update(load(V / s / stored, ids))
        print(f"\n### {model}\n\n{HEAD}")
        for name, ep in [("our harness (stored run)", ref)] + [(d.name, load(d, ids)) for d in mine]:
            both = [k for k in ep if k in ref]
            for label, keys in [(name, list(ep))] + ([(name + ", same cases in ours", None)] if name.startswith("our") is False and len(ep) < len(ref) else []):
                if keys is None:
                    o = stats(ref, both); print(row("our harness on those cases", o)); continue
                b = sum(1 for k in both if clean(ep[k]) and not clean(ref[k])); c = sum(1 for k in both if clean(ref[k]) and not clean(ep[k]))
                o = stats(ep, keys)
                out[f"{model}:{name}"] = dict(o, only_variant=b, only_ours=c, p=sign(b, c))
                extra = ""
                if not name.startswith("our"):
                    leak = sum(1 for t in ep.values() if t.get("outside"))
                    extra = f"{b}:{c} (p {sign(b, c):.3f}, n {len(both)}); sessions naming outside paths {leak}"
                print(row(label, o, extra))
if a.json:
    a.json.write_text(json.dumps(out, indent=1))
