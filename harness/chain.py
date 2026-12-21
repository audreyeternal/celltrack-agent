"""Running events (L0): ask the model about each event window, apply the answer, and open continuation
windows on either side while a cell's story is unfinished at the window edge.

When an answer leaves a cell in an unresolved state at the first or last window frame (shared, fragment or
missed mask), or the cell's track stops within 3 frames beyond the window, a continuation window is opened on
that side: it overlaps the previous one by 3 frames, which are drawn with the corrected labels, and the model
follows the cells on from there. A cell missed ("?") at the edge is followed by the disk its box placed there;
missed at the edge with no box, it has nothing to be followed by and the chain is left to a human (needs_review).
A cell found only in boxes, no tracker mask, is followed for chain.follow_missed frames at most.
"""
import itertools, json, os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np, tifffile
from .answer import apply, as_int, boxes, kept, scoped, corrected, to_int, pure_relabel
from . import config as cfg
from . import model as M
from .data import FnSeg, frame_stats, seg_of, track_parents, track_ranges
from .model import last_json, billed
from .prompt import build, motion



def open_ends(row, ext, fn, ranges, fs, shape, n_frames):
    """Cells whose story is not finished at the window edge -> {"before": [cell ids], "after": [...]}.
    fn: the labels this answer gave (cell ids as in ext)."""
    pol = cfg.policy()
    within, border = pol.frames("chain.track_stops_within"), pol.px("chain.border")
    cells = (row["answer"] or {}).get("cells") or []
    toks = [str(c.get("masks", "")).split() for c in cells]
    frames, out = row["frames"], {"before": [], "after": [], "stuck": []}
    toks = [(cid, t, c) for cid, t, c in zip(ext["ids"], toks, cells) if len(t) == len(frames)]
    for side, k, fb in (("before", 0, frames[0]), ("after", -1, frames[-1])):
        col = [t[k].replace("*", "") for _, t, _ in toks]
        fb2 = frames[1] if side == "before" else frames[-2]
        for cid, t, c in toks:
            tok = t[k]
            edge2 = t[:2] if side == "before" else t[-2:]
            if all(x in ("?", "-") for x in edge2) and "?" in edge2:
                # a missed cell at the edge that the answer boxed has a position, and the answer's disk there is
                # a mask the next window can follow it by; with no box (or no disk) a human has to look
                bx = boxes(c, row["t"], row["crop"]) if tok == "?" else {}
                if (fb in bx or fb2 in bx) and (fn(fb) == to_int(cid)).any():
                    out[side].append(cid)
                else:
                    out["stuck"].append((side, cid))
                continue
            # a partial mask (*) alone is not an open end: the cell is there, only its outline is too small
            odd = tok == "?" or "+" in tok or (tok != "-" and col.count(tok.replace("*", "")) > 1)
            if not odd and tok not in ("-", "?"):  # the raw track under the cell stops just beyond the window
                m = fn(fb) == to_int(cid)
                raw = seg_of(row["crop"])(fb)[m]
                raw = raw[raw > 0]
                if raw.size:
                    r = int(np.bincount(raw).argmax())
                    b, e = ranges.get(r, (0, n_frames - 1))
                    edge = e if side == "after" else b
                    if (side == "after" and fb <= e < min(fb + within, n_frames - 1)) or (side == "before" and max(fb - within, 0) < b <= fb):
                        y, x, _ = fs[edge][r]
                        odd = min(y, x, shape[0] - 1 - y, shape[1] - 1 - x) > border  # leaving the field of view is fine
            if odd:
                out[side].append(cid)
    return out


def told(lin, ext):
    """The lineage of the corrected labels after one more answer, {label: its mother's label}: the cells the answer
    listed have the story it gave them ("mother" or none), every other label keeps the lineage it had."""
    ids = {to_int(c) for c in ext["ids"]}
    out = {d: m for d, m in lin.items() if d not in ids and m not in ids}
    out.update({to_int(d): to_int(m) for d, m in ext["parents"].items()})
    return out


def flagged(e, fr, fn, raw, ids, edge):
    """The labels to flag in a planned window of frames fr: the event's flagged tracks under the ids the corrected
    labels fn give them there, and the cells the answer before listed (ids) that are there in the edge frame."""
    out = set()
    for f in range(fr[0], fr[1] + 1):
        out |= set(np.unique(fn(f)[np.isin(raw(f), e["focus"])]).tolist())
    L = fn(edge)
    out |= {to_int(c) for c in ids if (L == to_int(c)).any()}
    return sorted(int(x) for x in out if x)


def planned(e, raw, fn, lin, last, ask, over):
    """The planned windows of an event too long to ask at once (e["plan"], harness.events.planned), asked in order after
    its first window. Each begins with the last `over` frames of the window before, drawn with the corrected labels and
    settled: its answer changes the later frames only (harness.answer.kept), so every frame is decided by one window
    and the windows cannot contradict each other. Unlike a continuation opened for a cell left open, a planned window
    is flagged for all of the event's tracks (its own alarms lie in the new frames).
    last: (row, ext, out) of the window before; ask(event, fn, settled, side, lineage) -> row.
    -> (the rows, fn, lineage, last) after them."""
    rows = []
    for k, fr in enumerate(e.get("plan") or [], 1):
        edge = fr[0] + over - 1
        ce = dict(e, id=f"{e['id']}_p{k}", root=e["id"], t=edge, frames=fr, plan=[], planned=True,
                  focus=flagged(e, fr, fn, raw, last[1]["ids"], edge))
        row = ask(ce, fn, (fr[0], edge), "after", lin)
        rows.append(row)
        out, _, ext = apply(scoped(row), row, FnSeg(fn), edge)
        out = kept(out, row)
        fn, lin, last = corrected(fn, out, ext, row["frames"]), told(lin, ext), (row, ext, out)
    return rows, fn, lin, last


def run(a):
    """Run every sampled event of a.out/sample.json; options a.max_cont, a.max_views, ... that are None come from
    the policy. max_cont None: continuation windows are opened until no cell is open any more, a window fails to
    follow its cells, the movie ends or the event reaches max_cost."""
    card, pol = cfg.card(), cfg.policy()
    for k in ("max_cont", "max_views", "output_budget", "max_cost", "workers"):
        if getattr(a, k, None) is None:
            setattr(a, k, pol.get(f"chain.{k}"))
    over, extend = pol.frames("chain.overlap"), pol.frames("chain.extend")
    follow_missed = pol.frames("chain.follow_missed") if pol.get("chain.follow_missed", None) else float("inf")
    m = pol.get("model")
    agent_tools = pol.get("chain.agent_tools", 0)
    verify_tools = pol.get("chain.verify_tools", 0)
    sample = json.loads((a.out / "sample.json").read_text())
    out_path = a.out / "results.jsonl"
    done = {json.loads(l)["event"] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
    todo = [e for e in sample if e["id"] not in done and (not a.only or e["id"] in a.only)]
    mot = motion()
    args = SimpleNamespace(model=m["name"], output_budget=a.output_budget, answer_reserve=m["answer_reserve"],
                           temperature=m["temperature"], top_p=m["top_p"], chat_template_kwargs=None, extra_body=m["extra_body"])
    from openai import BadRequestError, OpenAI
    client = OpenAI(base_url=m["base_url"], api_key=os.environ[m["api_key_env"]], timeout=1800, max_retries=2)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    M.TOOL_CALL_SAFETY_CAP = a.max_views  # the call cuts tool calls here and asks for the answer
    n_frames = len(list(card.images_dir.glob("t*.tif")))
    shape = tifffile.imread(card.gt() / "SEG" / "man_seg000.tif").shape
    ranges, fs = track_ranges(), frame_stats(card.data_dir, card.sequence, n_frames, card.workspace / "frame_stats_cache.json")

    def ask(ev, fn=None, settled=None, side=None, parents=None):
        built, info = build(ev, mot, fn, settled, side, a.max_views, a.output_budget, parents)
        if not a.max_views:
            built.tools = []
        if verify_tools:  # draft from the images alone, then a second call checks it with the tools and revises
            from .agent import Window, loop, with_verify
            built.tools = []
            first = M.call_once_chat(client, built, args, a.out / "images")
            draft = last_json(first["text"])
            text = with_verify(built.text, ev, verify_tools, draft)
            out = loop(client, m["name"], text, built.images, Window(ev, info["letter"]), max_calls=verify_tools,
                       extra_body=json.loads(m["extra_body"]) if m["extra_body"] else None, temperature=m["temperature"],
                       top_p=m["top_p"], max_tokens=a.output_budget, inline=True)
            # a final that does not parse falls back to the draft
            res = {"text": out["final"] if last_json(out["final"]) is not None else first["text"],
                   "tool_log": [{"role": "draft", "content": first["text"]}] + out["messages"],
                   "usage": {"input_tokens": first["usage"]["input_tokens"] + out["usage"]["in"],
                             "output_tokens": first["usage"]["output_tokens"] + out["usage"]["out"], "reasoning_tokens": 0}}
        elif agent_tools:  # evidence tools of harness.agent (look beyond the window, native zoom, track history)
            from .agent import Window, loop, with_tools
            built.text = with_tools(built.text, ev, agent_tools)
            out = loop(client, m["name"], built.text, built.images, Window(ev, info["letter"]), max_calls=agent_tools,
                       extra_body=json.loads(m["extra_body"]) if m["extra_body"] else None, temperature=m["temperature"],
                       top_p=m["top_p"], max_tokens=a.output_budget, inline=True)
            res = {"text": out["final"], "tool_log": out["messages"],
                   "usage": {"input_tokens": out["usage"]["in"], "output_tokens": out["usage"]["out"], "reasoning_tokens": 0}}
        else:
            try:
                res = M.call_once_chat(client, built, args, a.out / "images")
            except BadRequestError as err:   # a window too large for the model's context is left unanswered: the tracker stays
                if "context length" not in str(err):
                    raise
                res = {"text": "", "tool_log": [{"role": "error", "content": str(err)}],
                       "usage": {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}}
        u = res["usage"]
        return {"event": ev["root"], "part": ev["id"], "side": side, "t": ev["t"], "crop": ev["crop"], "group": ev["group"],
                "focus_letters": [info["letter"][str(l)] for l in ev["focus"] if str(l) in info["letter"]],
                "settled": list(settled) if settled else None, "scope": pol.get("answer.scope", "window"),
                **({"planned": True} if ev.get("planned") else {}),
                "text": res["text"], "answer": last_json(res["text"]), "tool_log": res["tool_log"], "usage": u,
                "cost": billed(res) or round(u["input_tokens"] * m["prices"][m["name"]][0] + u["output_tokens"] * m["prices"][m["name"]][1], 4),
                "prompt": built.text, **info}

    def chain(e):
        rows = [ask(dict(e, root=e["id"]))]
        raw = seg_of(e["crop"])
        out, _, ext = apply(scoped(rows[0]), rows[0], raw, e["t"])   # a track-level root answer counts only for its tracks
        fn = corrected(raw, out, ext, rows[0]["frames"])
        lin = told(track_parents() if card.human.get("divides") else {}, ext)   # the lineage the corrected labels show
        review = []
        more, fn, lin, last = planned(e, raw, fn, lin, (rows[0], ext, out), ask, over)   # a long event's further windows
        rows += more
        for side in ("before", "after"):
            cur, cur_ext, cur_out = last if side == "after" else (rows[0], ext, out)
            blind = 0
            for step in itertools.count() if a.max_cont is None else range(a.max_cont):
                own = lambda f, o=cur_out: as_int(o[f][0]) if f in o else raw(f)
                oe = open_ends(dict(cur, answer=scoped(cur)), cur_ext, own, ranges, fs, shape, n_frames)
                review += [f"{sd}: cell {c} has no mask at the window edge" for sd, c in oe["stuck"] if sd == side]
                f0, f1 = cur["frames"][0], cur["frames"][-1]
                # the other side's windows may have renamed a cell since this answer: follow it under its current id
                edge = f1 if side == "after" else f0
                opened = []
                for c in oe[side]:
                    ids, n = np.unique(fn(edge)[own(edge) == to_int(c)], return_counts=True)
                    opened.append(int(ids[ids > 0][n[ids > 0].argmax()]) if (ids > 0).any() else to_int(c))
                if not opened or (side == "before" and f0 == 0) or (side == "after" and f1 == n_frames - 1):
                    break
                if sum(r["cost"] for r in rows) >= a.max_cost:
                    review.append(f"{side}: stopped at the cost cap with cells {opened} still open")
                    break
                if side == "after":
                    fr, t2, settled = [f1 - (over - 1), min(n_frames - 1, f1 + extend)], f1, (f1 - (over - 1), f1)
                else:
                    fr, t2, settled = [max(0, f0 - extend), f0 + (over - 1)], f0, (f0, f0 + (over - 1))
                ce = dict(e, id=f"{e['id']}_{side[0]}{step + 1}", root=e["id"], t=t2, frames=fr, focus=opened)
                row = ask(ce, fn, settled, side, lin)
                rows.append(row)
                # progress: the followed cells must be found in at least one new frame, in a mask or, missed, in a box
                new = [k for k, f in enumerate(row["frames"]) if not settled[0] <= f <= settled[1]]
                focus = set(row["focus_letters"])
                tied = [(str(c.get("masks", "")).split(), boxes(c, row["t"], row["crop"])) for c in scoped(row).get("cells") or []]
                masked = any(k < len(tk) and tk[k] not in ("?", "-") for tk, _ in tied for k in new)
                boxed = any(k < len(tk) and tk[k] == "?" and row["frames"][k] in bx for tk, bx in tied for k in new)
                if not (masked or boxed) and not scoped(row).get("spurious"):
                    row["discarded"] = True
                    review.append(f"{side}: could not follow cells {sorted(focus)} into t{fr[0]}-{fr[1]}")
                    break
                o2, _, ext2 = apply(scoped(row), row, FnSeg(fn), t2)
                fn = corrected(fn, o2, ext2, row["frames"])
                lin = told(lin, ext2)
                cur, cur_ext, cur_out = row, ext2, o2
                # a cell followed by its boxes alone (the tracker has no mask for it) is followed only so far:
                # a long gap is the screen's and the redrawing's job, not one window after another
                blind = blind + len(new) if boxed and not masked else 0
                if blind >= follow_missed:
                    break
        rows[0]["needs_review"] = review
        return rows

    import threading
    lock, spent = threading.Lock(), [sum(json.loads(l)["cost"] for l in out_path.read_text().splitlines()) if out_path.exists() else 0.0]
    def guarded(e):
        with lock:
            if spent[0] >= a.budget:
                return None
        rows = chain(e)
        with lock:
            spent[0] += sum(r["cost"] for r in rows)
        return rows
    with ThreadPoolExecutor(a.workers) as ex, open(out_path, "a") as fh:
        for rows in ex.map(guarded, todo):
            if rows is None:
                continue
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{rows[0]['event']} ({rows[0]['group']}): ${sum(r['cost'] for r in rows):.3f}, {len(rows)} window(s): "
                  + "; ".join(f"{r['part']} t{r['frames'][0]}-{r['frames'][-1]} {len((r['answer'] or {}).get('cells') or [])} cells"
                              f"{', spurious ' + str(len((r['answer'] or {}).get('spurious') or [])) if (r['answer'] or {}).get('spurious') else ''}"
                              for r in rows), flush=True)


def replay(rows, crop, t_root):
    """Re-apply a chain of answers (root window first, then continuations in the order they were asked).
    -> fn(frame) labels, every answered frame, {frame: (relabelled image, kinds)} of the last answer per frame."""
    raw = seg_of(crop)
    fn, finals, removed = raw, {}, {}
    for r in rows:
        if r.get("discarded"):
            continue
        out, _, ext = apply(scoped(r), r, FnSeg(fn) if fn is not raw else raw, r.get("t", t_root))
        out = kept(out, r)
        fn = corrected(fn, out, ext, r["frames"])
        finals.update(out)
        removed.update(ext.get("removed", {}))
    frames = sorted({f for r in rows for f in r["frames"]})
    return fn, frames, finals, removed


def roughness(labels, ids):
    """Sum over identities of |p_k - 2 p_(k-1) + p_(k-2)|: how far each step departs from moving on at the
    previous velocity. A wrong identity swap makes both tracks turn abruptly."""
    from scipy import ndimage
    pos = {}
    for f in sorted(labels):
        for i in ids:
            m = labels[f] == i
            if m.any():
                pos.setdefault(i, {})[f] = np.array(ndimage.center_of_mass(m))
    total = 0.0
    for p in pos.values():
        for f in p:
            if f - 1 in p and f - 2 in p:
                total += float(np.linalg.norm(p[f] - 2 * p[f - 1] + p[f - 2]))
    return total


def moves_links(answer):
    """True when a relabelling takes an existing tracker link apart: one letter in two successive frames given to two
    different cells (an identity swap). Joining a track that ends to one that starts (a break) moves no link."""
    cells = [str(c.get("masks", "")).split() for c in (answer or {}).get("cells") or []]
    n = max((len(c) for c in cells), default=0)
    owner = [{c[k]: i for i, c in enumerate(cells) if k < len(c) and c[k] != "-"} for k in range(n)]
    return any(l in owner[k + 1] and owner[k + 1][l] != i for k in range(n - 1) for l, i in owner[k].items())


def motion_check(r, seg, labels):
    """For a pure relabelling that moves tracker links, accept only if it makes the trajectories smoother. None = not
    applicable: not a pure relabelling, or one that only joins tracks (roughness cannot judge a join: the junction adds
    terms that the two separate tracks never had, so a join always looks rougher)."""
    if not pure_relabel(r["answer"]) or not moves_links(r["answer"]):
        return None
    track_of = {v: int(k) for k, v in r["letter"].items()}
    ids = {track_of[t] for c in r["answer"]["cells"] for t in str(c["masks"]).split() if t in track_of}
    before = roughness({f: seg(f) for f in labels}, ids)
    after = roughness(labels, ids)
    return {"before": round(before, 1), "after": round(after, 1), "accept": after < before}
