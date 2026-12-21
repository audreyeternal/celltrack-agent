"""Curated training rows for the agentic student from teacher trajectories and their value-of-information probes
(2026-11-25). Not "the successful episode with the fewest calls": every evidence call kept is one the student needs.

Per teacher trajectory (agentic_probe.py run) that removed its case's target without a new error, the probe
(agentic_voi.py --keep-turns) gives success(b): how often the student, made to decide after the teacher's first b
turns, gets it right, and the student's own decisions there. Then

  b*  the first boundary where the student decides right at least `theta` of the time and within `slack` of its best
      over all boundaries: the teacher's evidence up to b* is what the student needs, later evidence adds nothing
  row = the teacher's turns [0, b*) + one of the student's own right decisions at b*        (kind "student")
  when no boundary qualifies: the teacher's own turns up to its last edit, then its finish     (kind "teacher")

Calls that failed are dropped with their results, an evidence call repeated with the same arguments, and turns of text
without a call (the loop nudged the model on). A
decision whose text mentions being told to stop, or that has a failed call or a turn without a call, is not used.
Per case the row with the fewest evidence calls is kept (then: student decision first, then fewer output tokens).

  python scripts/train/agentic_curate.py --runs work/agentic/train1/qwen_think_v2 work/agentic/train1/carbon_v2 \\
      --voi work/agentic/voi_train --out work/agentic/sft1 [--theta 0.5 --slack 0.25 --val 0.05]

--fallback-runs (2026-11-26): runs that are read only for the cases no run of --runs gives a row for. They are meant
for the many samples per case of the DPO rounds (four at temperature 1 per round): the fewest-calls rule over that
many samples would pick the lucky blind guess, so of a case's fallback rows the one with the median number of evidence
calls is kept (the lower one of two).

--cases FILE (2026-11-26): a relabelled case set (agentic_cases.py relabel: a merge is also a target of the events on
the swallowed cell's track). An episode is then successful by the targets of FILE: the targets it was run with by
their stored `left`, a merge target added since by the fixed events of its score (agentic_cases._merge_gone). An
episode that left such a merge alone is no longer a row, and the row's case kind is the relabelled one. For a case
whose targets changed only the teacher's own episode is a row: the probes judged the student's decisions by the old
targets.
"""
import argparse, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.agentic.sft import to_row
from harness.agentic.tools import draws_disk, schemas_for
from scripts.run.agentic_probe import card_of

EV = ("zoom_in", "inspect_frames", "inspect_motion", "inspect_lineage", "find_candidates", "run_sam")
TOLD = re.compile(r"no (more |further )?(evidence )?(tools?|calls?) (remain|left|are available|available)|evidence tools|no more "
                  r"(evidence|tools|calls|looking)|decide now|forced|not available|without further (tools|evidence|looking)|as "
                  r"instructed|the instruction|(was|am|been|being) (told|asked) to|can(not|'t|no longer) (call|use|look|fetch|check|"
                  r"inspect|verify)|only apply_edit|only finish|from what (i|we) have seen so far|with what (i|we) have|no (more )?tools",
                  re.I)


_found = {}


def success(traj, relabelled=None):
    sc = traj.get("score") or {}
    if not sc:
        return False
    new = (relabelled or {}).get(traj["case"]["id"])
    if new is not None:
        if sc["introduced"]:
            return False
        if not new["targets"]:
            return not traj["case"]["targets"]
        from scripts.run.agentic_cases import _merge_gone, base_of
        key = lambda tg: json.dumps(tg.get("key", tg.get("ref"))) + str(tg["first"])
        old = {key(tg): x["left"] for tg, x in zip(traj["case"]["targets"], sc["targets"])}
        if set(old) - {key(tg) for tg in new["targets"]}:
            return False          # a target it was run with is gone (the reference changed): its score is not valid now
        for tg in new["targets"]:
            if key(tg) in old:
                if old[key(tg)]:
                    return False
            elif tg["kind"] == "merge":
                w = new["well"]
                if w not in _found:
                    _found[w] = {x[0]: x for x in base_of(w)[0]}
                if not _merge_gone(tg, sc["fixed"], _found[w]):
                    return False
            else:
                return False      # a new target of another kind cannot be told from the score
        return True
    if traj["case"]["targets"]:
        return sum(x["left"] for x in sc["targets"]) == 0 and not sc["introduced"]
    return not sc["introduced"]


def clean_turns(turns):
    """Turns without failed calls (their results dropped too); a turn left with no call and no text goes."""
    out, seen = [], set()
    for tr in turns:
        calls = []
        for c in tr["calls"]:
            if "| error]" in c["result"].split("\n")[0]:
                continue
            key = (c["name"], json.dumps(json.loads(c["arguments"]) if isinstance(c["arguments"], str) and c["arguments"].strip().startswith("{")
                                         else c["arguments"], sort_keys=True))
            if c["name"] in EV and key in seen:      # the same call again: nothing new
                continue
            seen.add(key)
            calls.append(c)
        if not calls:      # only failed or repeated calls, or text without a call (the loop nudged it on): the turn goes
            continue
        out.append({"content": tr.get("content") or "", "calls": calls})
    return out


def n_evidence(turns):
    return sum(1 for tr in turns for c in tr["calls"] if c["name"] in EV)


def candidates(traj, voi, theta, slack, decisions=1):
    """[(kind, turns, b)] for one successful teacher trajectory; up to `decisions` student rows (different right
    decisions after the same evidence)."""
    out = []
    J = voi["first_edit_turn"] if voi else None
    if voi and voi["curve"]:
        best = max(voi["curve"])
        for b, s in enumerate(voi["curve"]):
            if s >= theta and s >= best - slack:
                good = [p for p in voi["probes"] if p["b"] == b and p.get("success") and p.get("turns") and p["status"] == "finished"]
                good = [p for p in good if not any(TOLD.search(t["content"] or "") for t in p["turns"])]
                good = [p for p in good if all("| error]" not in c["result"].split("\n")[0] for t in p["turns"] for c in t["calls"])]
                good = [p for p in good if all(t["calls"] for t in p["turns"])]
                if good:
                    for p in sorted(good, key=lambda p: (len(p["turns"]), p.get("out_tokens", 0)))[:decisions]:
                        out.append(("student", clean_turns(traj["turns"][:b]) + [{"content": t["content"], "calls": t["calls"]} for t in p["turns"]], b))
                    break
    # the teacher's own: up to its last edit, then its finish (verifications after the last edit dropped)
    turns = traj["turns"]
    edits = [j for j, tr in enumerate(turns) if any(c["name"] == "apply_edit" and "| ok]" in c["result"].split("\n")[0] for c in tr["calls"])]
    fin = [j for j, tr in enumerate(turns) if any(c["name"] == "finish" for c in tr["calls"])]
    if fin:
        if edits:
            keep = turns[:edits[-1] + 1]
            fturn = turns[fin[-1]]
            keep = keep + [{"content": fturn.get("content") or "", "calls": [c for c in fturn["calls"] if c["name"] == "finish"]}]
        else:
            keep = turns[:fin[-1] + 1]
        out.append(("teacher", clean_turns(keep), J))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--fallback-runs", nargs="*", type=Path, default=[], help="only for cases without a row from --runs")
    ap.add_argument("--voi", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--slack", type=float, default=0.25)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--max-per-kind", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--decisions", type=int, default=1, help="rows per case from different right decisions after the same evidence")
    ap.add_argument("--cases", type=Path, help="a relabelled case set: success and the case kind are judged by its targets")
    a = ap.parse_args()
    tools = lambda case: schemas_for(card_of(case["well"]))      # of the case's card: with the division edits where cells divide
    relabelled = {c["id"]: c for c in json.loads(a.cases.read_text())} if a.cases else None
    by_case = defaultdict(list)
    stats = Counter()
    for run in a.runs + a.fallback_runs:
        for p in sorted(run.glob("*/trajectory.json")):
            t = json.loads(p.read_text())
            stats["episodes"] += 1
            if t["status"] != "finished" or not success(t, relabelled):
                stats["not successful"] += 1
                if relabelled and t["status"] == "finished" and success(t):
                    stats["  successful by the old targets only"] += 1
                continue
            changed = False
            if relabelled and t["case"]["id"] in relabelled:
                keys = lambda c: [json.dumps(tg.get("key", tg.get("ref"))) + str(tg["first"]) for tg in c["targets"]]
                changed = keys(relabelled[t["case"]["id"]]) != keys(t["case"])
                t["case"] = relabelled[t["case"]["id"]]
            vp = a.voi / run.name / t["case"]["id"] / "voi.json"
            voi = json.loads(vp.read_text()) if vp.exists() else None
            stats["with probe" if voi else "without probe"] += 1
            for kind, turns, b in candidates(t, voi, a.theta, a.slack, a.decisions):
                if changed and kind == "student":      # the probe judged the student's decision by the old targets
                    stats["student rows of relabelled cases left out"] += 1
                    continue
                if not turns or not any(c["name"] == "finish" for c in turns[-1]["calls"]):
                    stats["no finish at the end"] += 1
                    continue
                if draws_disk(turns):      # the edit grammar no longer has the disk (2026-11-25)
                    stats["draws a disk"] += 1
                    continue
                by_case[t["case"]["id"]].append({"run": run.name, "kind": kind, "turns": turns, "b": b, "case": t["case"],
                                                 "fallback": run in a.fallback_runs,
                                                 "system": t["system"], "start": t["start"], "n_ev": n_evidence(turns),
                                                 "teacher_ev": n_evidence(clean_turns(t["turns"])), "curve": (voi or {}).get("curve")})
    rows, meta = [], []
    for cid, cands in by_case.items():
        first = [x for x in cands if not x["fallback"]]
        if first:
            cands = first
            best = min(cands, key=lambda x: (x["n_ev"], x["kind"] != "student", sum(len(tr.get("content") or "") for tr in x["turns"])))
        else:
            stats["cases from fallback runs only"] += 1
            best = sorted(cands, key=lambda x: (x["n_ev"], sum(len(tr.get("content") or "") for tr in x["turns"])))[(len(cands) - 1) // 2]
        # the best row, and other right decisions after the same evidence (same run, same evidence calls) when asked for
        same = [x for x in cands if x is not best and x["kind"] == "student" and best["kind"] == "student" and x["run"] == best["run"]
                and x["n_ev"] == best["n_ev"]][: a.decisions - 1]
        for c in [best] + same:
            meta.append({"case": cid, "kind": c["case"]["kind"], "well": c["case"]["well"], "source": c["run"], "row_kind": c["kind"],
                         "evidence_calls": c["n_ev"], "teacher_evidence_calls": c["teacher_ev"], "b": c["b"], "curve": c["curve"]})
            rows.append(to_row(c["system"], c["start"]["text"], c["start"]["images"], c["turns"], tools(c["case"])))
    # cap per kind (counted in cases), split by case
    rng = random.Random(a.seed)
    case_ids = sorted({m["case"] for m in meta})
    rng.shuffle(case_ids)
    per, keep_cases = Counter(), []
    kind_of = {m["case"]: m["kind"] for m in meta}
    for cid in case_ids:
        if per[kind_of[cid]] < a.max_per_kind:
            keep_cases.append(cid); per[kind_of[cid]] += 1
    val_cases = set(keep_cases[:max(1, int(a.val * len(keep_cases)))])
    keep = [i for i in range(len(rows)) if meta[i]["case"] in set(keep_cases)]
    rng.shuffle(keep)
    n_val = sum(1 for i in keep if meta[i]["case"] in val_cases)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "train.jsonl", "w") as ft, open(a.out / "val.jsonl", "w") as fv, open(a.out / "meta.jsonl", "w") as fm:
        for i in keep:
            v = meta[i]["case"] in val_cases
            (fv if v else ft).write(json.dumps(rows[i]) + "\n")
            fm.write(json.dumps({**meta[i], "split": "val" if v else "train"}) + "\n")
    ev = [meta[i]["evidence_calls"] for i in keep]
    tev = [meta[i]["teacher_evidence_calls"] for i in keep]
    print(dict(stats))
    print(f"{len(keep)} rows ({n_val} val) from {len(keep_cases)} of {len(by_case)} cases; cases by kind {dict(per)}")
    print(f"row kinds: {dict(Counter(meta[i]['row_kind'] for i in keep))}; evidence calls per row: mean {sum(ev) / max(1, len(ev)):.2f} "
          f"(teacher's own {sum(tev) / max(1, len(tev)):.2f}); rows with no evidence call {sum(1 for e in ev if e == 0)}")


if __name__ == "__main__":
    main()
