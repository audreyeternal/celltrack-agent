"""Numbers for the paper's tables, Pareto figure (fig05) and radar figure (fig06) from the stored episodes.

Episodes that ran out of calls (no_finish) count with the state they left. Pooled set = all 387 in-distribution
test cases (173 ComplexEye in work/agentic/eval2 + 214 dividing in work/agentic/v6/test without bTrack:
CTC 02, DeepSea, DNN, TOIAM 03-04) + one or more zero-shot OOD sets (default: ood_bsub + ood_epicure =
260 OOD cases / 370 targets; pooled = 647 cases / 881 targets across all 7 collections).
Per model and group: targets removed / total, clean cases (all targets gone, no introduced error), introduced errors,
mean seconds, mean tool calls, mean input tokens (k), edit rejections (apply_edit calls whose status is not ok, share of
all apply_edit calls). Radar: targets removed by error kind, modality and collection.

  python experiments/agentic/paper_numbers.py [--ood ood_bsub ood_epicure] [--json out.json]
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--ood", nargs="+", default=["ood_bsub", "ood_epicure"], help="work/agentic/v6/<ood> ...")
ap.add_argument("--no-ce", action="store_true", help="omit ComplexEye (eval2) to reproduce 474-case dividing+OOD view")
ap.add_argument("--json", type=Path)
a = ap.parse_args()

MODELS = {  # name: (eval2 ComplexEye run, v6/test run, OOD run)
    "Base (off)": ("v6_base", "base", "base_off"),
    "Base (low)": ("v6_base_low_keep", "base_low_keep", "base_low_keep"),
    "Agent-SFT": ("v6_agent_sft_low_keep", "agent_sft_low_keep", "agent_sft_low_keep"),
    "Agent-DPO": ("v6_agent_dpo_low_keep", "agent_dpo_low_keep", "agent_dpo_low_keep"),
    "GLM 5.3 Flash": ("v6_glm53f", "glm53f", "glm53f"),
    "DeepSeek V4.1 Flash": ("v6_ds41f", "ds41f", "ds41f"),
    "GPT-6.2 Sol": ("v6_sol62", "sol62", "sol62"),
}
SETS = ([] if a.no_ce else [("ce", ROOT / "work/agentic/eval2")]) + [("id", ROOT / "work/agentic/v6/test")] + [
    (o, ROOT / f"work/agentic/v6/{o}") for o in a.ood
]


def collection(c, s):
    if s == "ce":
        return "ComplexEye"
    if s == "ood_bsub":
        return "B. subtilis"
    if s == "ood_epicure":
        return "EpiCure"
    if s != "id":
        return c.get("collection") or s
    return c.get("collection") or "ctc02"


def modality(c, s):
    if s in ("ce", "ood_bsub"):
        return "Brightfield"
    if s == "ood_epicure":
        return "Fluorescence"
    co = collection(c, s)
    if s != "id":
        return "Brightfield"
    if co == "ctc02":
        w = c["well"]
        return "Brightfield" if w.startswith(("BF", "DIC")) else "Phase contrast" if w.startswith("PhC") else "Fluorescence"
    return {"deepsea": "Phase contrast", "toiam": "Phase contrast", "dnn": "Fluorescence"}[co]


cases = {}
for s, d in SETS:
    for c in json.load(open(d / "cases.json")):
        if s == "id" and c.get("collection") == "btrack":
            continue
        cases[(s, c["id"])] = c

ep = defaultdict(dict)       # model -> (set, id) -> trajectory
for m, (ce_run, id_run, ood_run) in MODELS.items():
    for s, d in SETS:
        r = ce_run if s == "ce" else (id_run if s == "id" else ood_run)
        run_dir = d / r
        if not run_dir.exists():
            continue
        for f in run_dir.glob("*/trajectory.json"):
            t = json.load(open(f))
            k = (s, t["case"]["id"])
            if k in cases and t.get("score") and t.get("status") in ("finished", "no_finish"):
                ep[m][k] = t


def stats(m, keys):
    o = defaultdict(float)
    for k in keys:
        t = ep[m].get(k)
        if t is None:
            o["missing"] += 1; continue
        sc = t["score"]; tg = sc["targets"]
        o["n"] += 1; o["T"] += len(tg); o["rem"] += sum(1 for x in tg if x["left"] == 0)
        o["clean"] += sum(x["left"] for x in tg) == 0 and not sc["introduced"]
        o["new"] += len(sc["introduced"]); o["sec"] += t["seconds"]; o["calls"] += t["calls"]
        o["in"] += (t.get("usage") or {}).get("in", 0)
        o["nofin"] += (t.get("status") == "no_finish")
        for e in t["tool_log"]:
            if e["name"] == "apply_edit":
                o["edits"] += 1; o["rej"] += e["status"] != "ok"
        for x, ct in zip(tg, t["case"]["targets"]):
            o[f"kind:{ct['kind']}:T"] += 1; o[f"kind:{ct['kind']}:rem"] += x["left"] == 0
            c = cases[k]
            for key in (f"mod:{modality(c, k[0])}", f"col:{collection(c, k[0])}"):
                o[f"{key}:T"] += 1; o[f"{key}:rem"] += x["left"] == 0
    return o


def line(o):
    n = o["n"] or 1
    return (f"n {int(o['n'])} (miss {int(o['missing'])}, nf {int(o['nofin'])}) removed {int(o['rem'])}/{int(o['T'])} = {100 * o['rem'] / max(o['T'], 1):.1f}% "
            f"clean {int(o['clean'])} = {100 * o['clean'] / n:.1f}% new {int(o['new'])} time {o['sec'] / n:.0f}s "
            f"calls {o['calls'] / n:.2f} in {o['in'] / n / 1000:.1f}k rej {100 * o['rej'] / max(o['edits'], 1):.1f}%")


out = {}
id_keys = [k for k in cases if k[0] in ("ce", "id")]
ood_keys = [k for k in cases if k[0] not in ("ce", "id")]
for m in MODELS:
    out[m] = {}
    print(f"== {m}")
    for g, keys in [("id", id_keys), ("ood", ood_keys), ("pooled", id_keys + ood_keys)]:
        o = stats(m, keys); out[m][g] = dict(o)
        print(f"  {g:12s} {line(o)}")
    for s in a.ood:
        co = collection(next(cases[k] for k in ood_keys if k[0] == s), s)
        o = stats(m, [k for k in ood_keys if k[0] == s]); out[m][co] = dict(o)
        print(f"  {co:12s} {line(o)}")
if a.json:
    a.json.write_text(json.dumps(out, indent=1))
