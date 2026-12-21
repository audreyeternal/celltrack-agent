"""Preference pairs for trajectory-level DPO from the student's own samples (2026-11-25): the RL step after SFT.

Every sample of a case (agentic_probe.py run, several seeds) gets a reward that says what the user asked for: the
target removed, no new errors, few calls.

  R = 1 [target removed; for a false alarm: no new error]  + 0.1 min(errors fixed, 4)  - 1.0 per new error
      - 0.05 per evidence call - 0.1 per failed call - 0.5 if the episode did not end with finish

Per case: chosen = the best sample among those that made no new error and ended with finish (it may leave the target:
then the pair teaches restraint); rejected = the worst sample; kept when R(chosen) - R(rejected) >= --gap and the
rejected one is not right. When every sample is right, an efficiency pair (chosen with at least --calls fewer evidence
calls) is kept instead. A sample with a turn that has no tool call (the loop nudged it)
is not used: ms-swift takes no user turn inside a response. Rows: the chosen conversation as `messages` and `images`
(harness.agentic.sft.to_row), the rejected one from its first assistant turn on as `rejected_response`, with
`rejected_images`.

  python scripts/train/agentic_pairs.py --runs work/agentic/train1/rl1_s1 ... --out work/agentic/rl1 [--gap 0.4 --calls 4]

--rule v2 (2026-11-26). The rule above made run_sam the losing side: on misses a sample that only links across the
unmasked frames harms nothing and so was chosen (39 times in round one, rejected 5 times), the samples that tried a
SAM mask were the rejected ones, run_sam paid the call cost, and whole-trajectory pairs lowered it with the bad edit
(episodes with run_sam: 127 chosen, 248 rejected). v2:

  R = share of the target's items removed (false alarm: 1 without a new error) + errors fixed - new errors
      - 0.1 per failed call - 0.5 if the episode did not end with finish          (no cost per call)

A group is the episodes of one case that are compared: the samples of --runs (free episodes from the same start), or
with --fork ORIGIN RUN ... one recorded episode of ORIGIN and the continuations of its prefix in the RUNs
(agentic_takeover.py --which; the prefix is the turns before the first edit, so chosen and rejected share every
evidence call and differ in the decision; failed calls are then counted after the prefix only). --teacher RUN ...
names runs whose clean episodes may be the chosen side: as ORIGIN of a fork group, and in the free group of a case
none of whose samples is clean.

chosen = the best clean sample of the student; if it has none, a teacher's clean episode; if there is none either, the
best sample without a new error that ended with finish (ties: fewer looks, run_sam not counted; with --thinking then
fewer output tokens). No disk, as before.
It is paired with the student's samples that are not clean and whose R is lower by --gap2, the worst first, at most
--max-pairs a group:
  completion  the rejected one did no harm but left more of the target (the half repair)
  outcome     the chosen one removed some of the target, the rejected one no more of it and made new errors
  restraint   only when no sample removed more of the target than the chosen one and the rejected one made more
              errors than it fixed (so never against a teacher's repair)
Validation pairs are whole cases. --cap N keeps at most N pairs: every group's first pair before any second one.

  python scripts/train/agentic_pairs.py --rule v2 --runs D/v3_s1 D/v3_s2 D/v3_s3 D/v3_s4 --teacher D/sol62_v2 \\
      --fork D/v3_s1 D/v3_fork_own_k1 D/v3_fork_own_k2 --fork D/sol62_v2 D/v3_fork_sol_k1 D/v3_fork_sol_k2 --out work/agentic/rl3

--on-policy (2026-11-26, after work/agentic/rl3): a teacher's episode is never the chosen side. With a teacher's
episode chosen against the student's own samples the two sides differ in who wrote them, and DPO learned that: the
teacher never calls zoom_in and makes runs of run_sam, and the model trained on those pairs (agentic_rl3_27b) gave up
zoom_in (218 -> 10 calls on the test cases) and ran run_sam three times as often, with more new errors. A teacher's
episode is still the prefix of a fork group, and still stops a restraint pair where it got further than the student.
--exclude-cases FILE keeps a case list out of the pairs (the held-out cases a checkpoint is chosen on).

--cut-rejected N (2026-12-11, Qwen4 at thinking low; needs --thinking). Qwen4 loses episodes to turns that think until
the token limit and make no call. Such a sample is not usable as a row past that
turn (the loop's nudge is a user turn), and until now it was left out, so nothing in the pairs said that it is the
worse way to go. With N > 0 a sample whose first turn without a call was cut by the token limit is kept up to and
including that turn, and in the free group of a case that has a clean sample of the student it is the rejected side
of up to N pairs of kind `runaway` (chosen: that clean sample). The row then ends with the cut reasoning, closed by
the template with </think><|im_end|>, which the model never wrote: scripts/train/dpo_qwen4_split_cut.py takes those
two tokens out of the rejected side's loss.
"""
import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.agentic.sft import to_row
from harness.agentic.tools import draws_disk, schemas_for
from scripts.run.agentic_probe import card_of

EV = ("zoom_in", "inspect_frames", "inspect_motion", "inspect_lineage", "find_candidates", "run_sam")


def reward(t):
    sc = t["score"]
    case = t["case"]
    clean = (sum(x["left"] for x in sc["targets"]) == 0) if case["targets"] else True
    new = len(sc["introduced"])
    log = t.get("tool_log", [])
    ev = sum(1 for l in log if l["name"] in EV)
    failed = sum(1 for l in log if l["status"] == "error")
    r = (1.0 if clean else 0.0) + 0.1 * min(len(sc["fixed"]), 4) - 1.0 * new - 0.05 * ev - 0.1 * failed \
        - (0.5 if t["status"] != "finished" else 0.0)
    return r, clean and new == 0, ev, new == 0 and t["status"] == "finished"


LOOK = EV[:-1]


def first_edit_turn(t):
    for j, tr in enumerate(t["turns"]):
        if any(c["name"] in ("apply_edit", "finish") for c in tr["calls"]):
            return j
    return len(t["turns"])


def reward2(t, start=0):
    """v2, calls counted from turn `start` on: reward, share of the target removed, harmless, clean, looks, new, fixed."""
    sc = t["score"]
    new, fixed = len(sc["introduced"]), len(sc["fixed"])
    of = sum(x["of"] for x in sc["targets"])
    frac = 1 - sum(x["left"] for x in sc["targets"]) / of if of else float(new == 0)
    calls = [c for tr in t["turns"][start:] for c in tr["calls"]]
    fin = t["status"] == "finished"
    r = frac + fixed - new - 0.1 * sum(1 for c in calls if "| error]" in (c.get("result") or "").split("\n")[0]) - (0.0 if fin else 0.5)
    ok = new == 0 and fin and not draws_disk(t["turns"])
    return {"r": r, "frac": frac, "harmless": ok, "clean": ok and frac == 1, "looks": sum(1 for c in calls if c["name"] in LOOK),
            "new": new, "fixed": fixed, "out": (t.get("usage") or {}).get("out", 0)}


def pairs_v2(students, teachers, gap, max_pairs, start=0, on_policy=False, brief=False):
    """[(pair kind, chosen, rejected, R chosen, R rejected, chosen is a teacher's)] of one group, or None without a chosen one.
    on_policy: a teacher's episode is never the chosen side (it still bounds the restraint pairs).
    brief (with --thinking, 2026-11-28): among samples level in reward and looks, the one that wrote the fewest tokens
    is chosen (its reasoning is the shortest), so that the preferred side is not the slower one."""
    S = [(reward2(t, start), t) for t in students]
    T = [x for x in ((reward2(t, start), t) for t in teachers) if x[0]["clean"]]
    best = lambda xs: max(xs, key=lambda x: (x[0]["r"], -x[0]["looks"], -x[0]["out"] if brief else 0))
    clean = [x for x in S if x[0]["clean"]]
    harmless = [x for x in S if x[0]["harmless"]]
    if clean:
        (c, chosen), by_teacher = best(clean), False
    elif T and not on_policy:
        (c, chosen), by_teacher = best(T), True
    elif harmless:
        (c, chosen), by_teacher = best(harmless), False
    else:
        return None
    top = max([x[0]["frac"] for x in S] + [x[0]["frac"] for x in T] + [c["frac"]])
    out = []
    for r, rej in sorted(S, key=lambda x: x[0]["r"]):
        if rej is chosen or r["clean"] or c["r"] - r["r"] < gap or len(out) >= max_pairs:
            continue
        if r["harmless"] and c["frac"] > r["frac"]:
            kind = "completion"
        elif c["frac"] > 0 and c["frac"] >= r["frac"] and r["new"] > 0:
            kind = "outcome"
        elif not by_teacher and c["frac"] >= top and r["new"] > r["fixed"]:
            kind = "restraint"
        else:
            continue
        out.append((kind, chosen, rej, c["r"], r["r"], by_teacher))
    return out


def usable(t):
    return t["status"] in ("finished", "max_turns") and t.get("score") and all(tr["calls"] for tr in t["turns"])


def cut_at_runaway(t):
    """The episode up to and including its first turn without a call, when the token limit cut that turn while it was
    still reasoning (--cut-rejected); None otherwise."""
    j = next((k for k, tr in enumerate(t.get("turns") or []) if not tr["calls"]), None)
    if j is None or not t.get("keep_reasoning") or not t.get("score"):
        return None
    tr = t["turns"][j]
    if tr.get("finish_reason") != "length" or not (tr.get("reasoning") or "").strip() or (tr.get("content") or "").strip():
        return None
    return {**t, "turns": t["turns"][:j + 1], "cut_turn": j}


def best_clean(students, start=0, brief=False):
    """The clean sample pairs_v2 would choose, with its reward; None when the student has no clean sample."""
    clean = [x for x in ((reward2(t, start), t) for t in students) if x[0]["clean"]]
    return max(clean, key=lambda x: (x[0]["r"], -x[0]["looks"], -x[0]["out"] if brief else 0)) if clean else None


def row_tokens(t):
    """The length of the episode as a row, in the server's tokens: the last turn's prompt and its answer. Only a run
    with --keep-reasoning has its whole sequence in the last prompt (loop.turns writes the turn's usage since
    2026-11-28); None where it is not recorded."""
    u = t["turns"][-1].get("usage") if t["turns"] else None
    return u["in"] + u["out"] if u and t.get("keep_reasoning") else None


def response(t, thinking=None):
    """The trajectory as a row, cut after its last assistant turn; the tools are those of the case's card (with the
    division edits where the cells divide). thinking: an effort name writes the turns' reasoning into the row
    (harness.agentic.sft.to_row)."""
    row = to_row(t["system"], t["start"]["text"], t["start"]["images"], t["turns"], schemas_for(card_of(t["case"]["well"])),
                 thinking=thinking)
    msgs = row["messages"]
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    n_img = sum(m["content"].count("<image>") for m in msgs if isinstance(m.get("content"), str))
    row["images"] = row["images"][:n_img]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gap", type=float, default=0.4)
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--rule", choices=("v1", "v2"), default="v1")
    ap.add_argument("--fork", nargs="+", type=Path, action="append", default=[], metavar="RUN",
                    help="v2: ORIGIN RUN ...: the episodes of ORIGIN, each with the continuations of its prefix in the RUNs")
    ap.add_argument("--teacher", nargs="+", type=Path, default=[], help="v2: runs whose clean episodes may be the chosen side")
    ap.add_argument("--cap", type=int, default=0, help="v2: at most this many pairs (0: all)")
    ap.add_argument("--on-policy", action="store_true", help="v2: both sides are the student's own samples; a teacher's episode is never chosen")
    ap.add_argument("--exclude-cases", type=Path, help="v2: a case list (json) kept out of the pairs, e.g. a held-out set for choosing the checkpoint")
    ap.add_argument("--gap2", type=float, default=0.5, help="v2: least reward difference of a pair")
    ap.add_argument("--max-pairs", type=int, default=3, help="v2: pairs per case")
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--thinking", default="", help="an effort name (low): the rows carry every turn's reasoning and are rendered "
                    "with thinking on at that effort; for samples run with --effort and --keep-reasoning")
    ap.add_argument("--max-row-tokens", type=int, default=0, help="samples of --runs whose row is longer are not used (DPO "
                    "holds the logits of both sides over the whole vocabulary: 253 GiB at 32000 tokens); 0: no limit")
    ap.add_argument("--cut-rejected", type=int, default=0, help="v2 with --thinking: up to this many pairs a case whose rejected side "
                    "is a sample cut at a turn that thought until the token limit (kind runaway); 0: such samples are left out")
    ap.add_argument("--mask-fork-prefix", action="store_true",
                    help="v2: on fork pairs, set loss=False on the shared leading assistant turns before the fork cut")
    a = ap.parse_args()
    by = defaultdict(list)
    cut_by = defaultdict(list)
    cut_fork = {}                                 # (origin, case id) -> cut continuations of that origin's prefix
    pairs, stats = [], Counter()
    if a.cut_rejected and not a.thinking:
        raise SystemExit("--cut-rejected needs --thinking")
    for run in a.runs:
        for p in run.glob("*/trajectory.json"):
            t = json.loads(p.read_text())
            if not usable(t):
                c = cut_at_runaway(t) if a.cut_rejected else None
                if c is not None:
                    if a.max_row_tokens and (row_tokens(c) or 0) > a.max_row_tokens:
                        stats["cut samples over the row limit"] += 1
                    else:
                        stats["cut samples"] += 1
                        cut_by[t["case"]["id"]].append(c)
                continue
            if a.thinking and not t.get("keep_reasoning"):
                raise SystemExit(f"{p}: --thinking needs samples run with --keep-reasoning")
            if a.max_row_tokens and (row_tokens(t) or 0) > a.max_row_tokens:
                stats["samples over the row limit"] += 1
                continue
            stats["samples"] += 1
            by[t["case"]["id"]].append(t)
    ev_of = lambda t: sum(1 for l in t.get("tool_log", []) if l["name"] in EV)
    load = lambda run: {p.parent.name: t for p in run.glob("*/trajectory.json") for t in [json.loads(p.read_text())] if usable(t)}
    groups = []                                   # (group kind, origin, case id, students, teachers, first turn compared)
    if a.rule == "v2":
        teach = {str(r.resolve()): load(r) for r in a.teacher}
        for cid, ts in by.items():
            groups.append(("free", "", cid, ts, [T[cid] for T in teach.values() if cid in T], 0))
        for origin, *conts in a.fork:
            O = teach.get(str(origin.resolve())) or load(origin)
            C = [load(r) for r in conts]
            Cut = defaultdict(list)             # continuations cut at a runaway turn (--cut-rejected), by case
            for r in conts if a.cut_rejected else ():
                for p in r.glob("*/trajectory.json"):
                    t = json.loads(p.read_text())
                    c = None if usable(t) else cut_at_runaway(t)
                    if c is not None:
                        Cut[t["case"]["id"]].append(c)
            fits = lambda t: not a.max_row_tokens or (row_tokens(t) or 0) <= a.max_row_tokens
            for cid, o in O.items():
                J = first_edit_turn(o)
                same = lambda t: (t.get("takeover") or {}).get("cut") == J
                forks = [c[cid] for c in C if cid in c and same(c[cid])]
                stats["fork samples over the row limit"] += sum(1 for t in forks if not fits(t))
                forks = [t for t in forks if fits(t)]
                cuts = [t for t in Cut.get(cid, ()) if same(t) and t["cut_turn"] >= J]
                stats["cut fork samples over the row limit"] += sum(1 for t in cuts if not fits(t))
                cuts = [t for t in cuts if fits(t)]
                stats["cut fork samples"] += len(cuts)
                if forks or cuts:
                    is_t = str(origin.resolve()) in teach
                    own = [] if is_t or not fits(o) else [o]
                    groups.append(("fork", origin.name, cid, forks + own, [o] if is_t else [], J))
                    cut_fork[(origin.name, cid)] = cuts
    held = {c["id"] for c in json.loads(a.exclude_cases.read_text())} if a.exclude_cases else set()
    for gkind, origin, cid, ts, teachers, J in groups:
        if cid in held:
            stats["groups of held-out cases"] += 1
            continue
        stats[f"{gkind} groups"] += 1
        found = pairs_v2(ts, teachers, a.gap2, a.max_pairs, J, a.on_policy, brief=bool(a.thinking))
        if found is None:
            stats[f"{gkind}: no harmless sample"] += 1
        elif not found:
            stats[f"{gkind}: no pair"] += 1
        cuts = (cut_by.get(cid) if gkind == "free" else cut_fork.get((origin, cid))) if a.cut_rejected else None
        if cuts:
            bc = best_clean(ts, J, brief=bool(a.thinking))
            if bc is not None:
                found = list(found or ()) + [("runaway", bc[1], c, bc[0]["r"], -0.5, False) for c in cuts[:a.cut_rejected]]
        for rank, (kind, chosen, rejected, rc, rr, by_teacher) in enumerate(found or ()):
            stats[f"{gkind}: {kind}" + (" (teacher chosen)" if by_teacher else "")] += 1
            c, r = response(chosen, a.thinking), response(rejected, a.thinking)
            if a.mask_fork_prefix and gkind == "fork" and J > 0:
                for ms in (c["messages"][2:], r["messages"][2:]):
                    seen_asst = 0
                    for m in ms:
                        if m.get("role") == "assistant":
                            if seen_asst < J:
                                m["loss"] = False
                            seen_asst += 1
            pairs.append({"messages": c["messages"], "images": c["images"], "tools": c["tools"],
                          **({"chat_template_kwargs": c["chat_template_kwargs"]} if a.thinking else {}),
                          "rejected_response": r["messages"][2:], "rejected_images": r["images"],
                          "_meta": {"case": cid, "kind": chosen["case"]["kind"], "pair": kind, "group": gkind, "origin": origin,
                                    "row_tokens": [row_tokens(chosen), row_tokens(rejected)],
                                    "teacher_chosen": by_teacher, "rank": rank, "r_chosen": round(rc, 2), "r_rejected": round(rr, 2),
                                    "calls": [ev_of(chosen), ev_of(rejected)],
                                    "out_tokens": [(t.get("usage") or {}).get("out", 0) for t in (chosen, rejected)],
                                    "run_sam": [sum(1 for tr in t["turns"] for c in tr["calls"] if c["name"] == "run_sam")
                                                for t in (chosen, rejected)]}})
    for cid, ts in by.items() if a.rule == "v1" else ():
        scored = [(reward(t), t) for t in ts]
        # no new error, finished, and no mask drawn as a disk (gone from the edit grammar, 2026-11-25): may be chosen
        harmless = [x for x in scored if x[0][3] and not draws_disk(x[1]["turns"])]
        stats["cases"] += 1
        if not harmless:
            stats["no harmless sample"] += 1
            continue
        (rc, okc, evc, hc), chosen = max(harmless, key=lambda x: x[0][0])
        (rr, okr, evr, hr), rejected = min(scored, key=lambda x: x[0][0])
        kind = None
        if rc - rr >= a.gap and not okr:
            kind = "outcome" if okc else "restraint"     # restraint: chosen leaves the target but harms nothing
        elif okc and okr and evr - evc >= a.calls:
            kind = "efficiency"
        if kind is None:
            stats["no pair"] += 1
            continue
        stats[kind] += 1
        c, r = response(chosen), response(rejected)
        pairs.append({"messages": c["messages"], "images": c["images"], "tools": c["tools"],
                      "rejected_response": r["messages"][2:], "rejected_images": r["images"],
                      "_meta": {"case": cid, "kind": chosen["case"]["kind"], "pair": kind, "r_chosen": round(rc, 2),
                                "r_rejected": round(rr, 2), "calls": [evc, evr]}})
    rng = random.Random(a.seed)
    rng.shuffle(pairs)
    n_val = max(1, int(a.val * len(pairs))) if pairs else 0
    if a.rule == "v2" and a.cap and len(pairs) > a.cap:      # the pairs were shuffled above; sorted() keeps that order within a rank
        pairs = sorted(pairs, key=lambda p: p["_meta"]["rank"])[:a.cap]
        stats["kept under the cap"] = len(pairs)
    if a.rule == "v2" and pairs:                  # whole cases in the validation part
        cases = sorted({p["_meta"]["case"] for p in pairs})
        rng.shuffle(cases)
        val = set(cases[:max(1, int(a.val * len(cases)))])
        pairs.sort(key=lambda p: p["_meta"]["case"] not in val)
        n_val = sum(1 for p in pairs if p["_meta"]["case"] in val)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "train.jsonl", "w") as ft, open(a.out / "val.jsonl", "w") as fv, open(a.out / "meta.jsonl", "w") as fm:
        for n, p in enumerate(pairs):
            meta = p.pop("_meta")
            (fv if n < n_val else ft).write(json.dumps(p) + "\n")
            fm.write(json.dumps({**meta, "split": "val" if n < n_val else "train"}) + "\n")
    print(dict(stats))
    metas = [json.loads(l) for l in open(a.out / "meta.jsonl")]
    if a.thinking and metas:       # the side DPO prefers should not be the one that writes more
        mean = lambda k, j: round(sum(m[k][j] or 0 for m in metas) / len(metas))
        print(f"output tokens an episode: chosen {mean('out_tokens', 0)}, rejected {mean('out_tokens', 1)}; row tokens: chosen "
              f"{mean('row_tokens', 0)}, rejected {mean('row_tokens', 1)}; calls: chosen {mean('calls', 0)}, rejected {mean('calls', 1)}")
    print(f"{len(pairs)} pairs ({n_val} val) -> {a.out}; by kind "
          f"{dict(Counter(m['kind'] for m in metas))}; by pair {dict(Counter(m['pair'] for m in metas))}")


if __name__ == "__main__":
    main()
