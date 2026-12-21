"""What the three text tools (inspect_lineage, inspect_motion, find_candidates) do for a run of agentic_probe.py,
read off its stored trajectories. Nothing is run.

  attrib DIR...        for every error the run removed: which observation showed its place to the model first, a
                       picture or a text tool; and the part every text-tool call played
  coords DIR...        the points the model acts on (positive SAM points, split points): had it been given a coordinate
                       within 3 px before, and by what
  compare NAME=DIR...  runs of the same cases side by side (targets, errors fixed and new, calls, cost)

An error counts as shown by a picture when a picture of one of its frames held its position (for a break or a wrong
link: of its last frame, where the other half is), and by a text tool when the tool's text gave a position within
25 px of it in such a frame. Only observations before the edit that touches those frames count. "Same turn" means
picture and text were asked for in one turn, so neither led to the other. This says who showed a place first, not
whether the model would have found it without the tool: for that, run without the tools (agentic_probe_notext.py).
"""
import argparse, collections, glob, json, re
import numpy as np

TXT = {"inspect_lineage", "inspect_motion", "find_candidates"}
R_TXT = 25
ORDER = ["picture first", "picture only", "same turn", "text first", "text only", "neither"]
ROLES = ["first", "same turn", "after a picture", "nothing repaired there", "check after the last edit"]


def trajectories(d):
    for f in sorted(glob.glob(str(d) + "/*/trajectory.json")):
        t = json.load(open(f))
        if "score" in t:
            yield t


def reveals(name, text, args):
    """-> pictures [(frame, x0, y0, x1, y1)], positions in text [(frame, x, y)] of one tool result."""
    pics, men = [], []
    if name == "inspect_frames":
        for m in re.finditer(r"frame (\d+): region x (-?\d+)-(-?\d+), y (-?\d+)-(-?\d+)", text):
            f, x0, x1, y0, y1 = map(int, m.groups())
            pics.append((f, x0, y0, x1, y1))
    elif name == "zoom_in":
        m = re.search(r"Frame (\d+), region x (-?\d+)-(-?\d+), y (-?\d+)-(-?\d+)", text)
        if m:
            f, x0, x1, y0, y1 = map(int, m.groups())
            pics.append((f, x0, y0, x1, y1))
    elif name == "run_sam":
        for m in re.finditer(r"frame (\d+): \d+ px at \((\d+),(\d+)\)", text):
            f, x, y = map(int, m.groups())
            pics.append((f, x - 30, y - 30, x + 30, y + 30))
    elif name == "inspect_motion":
        men += [(int(m[1]), float(m[2]), float(m[3])) for m in re.finditer(r"f(\d+): \(([\d.]+),([\d.]+)\)", text)]
    elif name in ("inspect_lineage", "find_candidates"):
        men += [(int(m[1]), float(m[2]), float(m[3])) for m in re.finditer(r"in frame (\d+) at \((\d+),(\d+)\)", text)]
        if name == "find_candidates":      # its picture: the frame of the track's end, a box around the end
            m = re.search(r"(?:ends|starts) in frame (\d+).*? at \((\d+),(\d+)\)", text)
            if m:
                r = float((args or {}).get("search_radius") or 50) + 20
                f, x, y = int(m[1]), int(m[2]), int(m[3])
                pics.append((f, x - r, y - r, x + r, y + r))
    return pics, men


def attrib_run(d):
    rows, roles, per_tool = [], collections.Counter(), collections.defaultdict(collections.Counter)
    rank = {"first": 0, "same turn": 1, "after a picture": 2}
    for t in trajectories(d):
        c = t["case"]
        y0, x0, y1, x1 = c["crop"]
        obs = [(-1, "start", [(c["t"], x0, y0, x1, y1)], [], -1)]       # (turn, tool, pictures, positions, index)
        edits = []
        for tu in t["turns"]:
            for k in tu["calls"]:
                if "| ok]" not in k["result"].split("\n")[0]:
                    continue
                try:
                    args = json.loads(k["arguments"])
                except Exception:
                    args = {}
                if k["name"] == "apply_edit":
                    fr = set()
                    for m in re.finditer(r"frames? (\d+)(?:-(\d+))?", k["result"]):
                        a = int(m[1])
                        fr |= set(range(a, min(int(m[2] or a), a + 400) + 1))
                    for m in re.finditer(r"from frame (\d+) to (\d+)", k["result"]):
                        fr |= {int(m[1]), int(m[2])}
                    edits.append((tu["turn"], fr))
                elif k["name"] != "finish":
                    obs.append((tu["turn"], k["name"], *reveals(k["name"], k["result"], args), len(obs)))
        last_edit = edits[-1][0] if edits else 10 ** 6
        targets = {(x["kind"], x["first"], x["last"]) for x in c["targets"]}
        best = {}
        for kind, a, b, (x, y) in t["score"]["fixed"]:
            need = {b} if kind in ("break", "wrong link") else set(range(a, b + 1))
            cut = next((tn for tn, fr in edits if fr & set(range(a - 1, b + 2))), last_edit)
            pic = lambda o: any(g in need and p0 <= x <= p1 and q0 <= y <= q1 for g, p0, q0, p1, q1 in o[2])
            txt = lambda o: o[1] in TXT and any(g in need and np.hypot(mx - x, my - y) <= R_TXT for g, mx, my in o[3])
            tp = min((o[0] for o in obs if o[0] < cut and pic(o)), default=None)
            tt = min((o[0] for o in obs if o[0] < cut and txt(o)), default=None)
            cls = ("neither" if tp is None and tt is None else "text only" if tp is None else "picture only" if tt is None
                   else "text first" if tt < tp else "same turn" if tt == tp else "picture first")
            rows.append((c["id"], c["kind"], kind, a, b, (kind, a, b) in targets, cls))
            for o in obs:
                if o[0] < cut and txt(o):
                    r = "first" if tp is None or o[0] < tp else "same turn" if o[0] == tp else "after a picture"
                    if o[4] not in best or rank[r] < rank[best[o[4]]]:
                        best[o[4]] = r
        for o in obs:
            if o[1] in TXT:
                r = best.get(o[4]) or ("check after the last edit" if o[0] > last_edit else "nothing repaired there")
                roles[r] += 1
                per_tool[o[1]][r] += 1
    return rows, roles, per_tool


def attrib(a):
    for d in a.dirs:
        rows, roles, per_tool = attrib_run(d)
        print("==", d)
        for name, sel in (("all fixed", rows), ("target", [r for r in rows if r[5]]), ("beside target", [r for r in rows if not r[5]])):
            n = collections.Counter(r[6] for r in sel)
            print(f"  {name:14}{len(sel):>4}  " + "  ".join(f"{k} {n[k]}" for k in ORDER))
        print(f"  text calls {sum(roles.values())}: " + "  ".join(f"{k} {roles[k]}" for k in ROLES))
        for tool, c in per_tool.items():
            print(f"    {tool:16}{sum(c.values()):>4}: " + "  ".join(f"{k} {c[k]}" for k in ROLES))
        if a.verbose:
            for r in rows:
                if r[6] in ("text first", "text only", "neither"):
                    print("     ", *r)


def coords(a):
    xy = re.compile(r"\((\d+(?:\.\d+)?),\s?(\d+(?:\.\d+)?)\)")
    src_names = ("text tool only", "text tool and others", "start message", "picture tool's text", "none (read off the picture)")

    def points(name, args):
        out = []
        if name == "run_sam":
            lab = args.get("point_labels") or [1] * len(args.get("points") or [])
            out += [("sam point", p) for p, l in zip(args.get("points") or [], lab) if l == 1]
        if name == "apply_edit":
            out += [("split point", p) for e in args.get("edits") or [] if e.get("operation") == "split_detection" for p in e.get("points") or []]
        return [(k, p) for k, p in out if isinstance(p, list) and len(p) == 2]

    for d in a.dirs:
        n = collections.defaultdict(collections.Counter)
        for t in trajectories(d):
            seen = {"start": [(float(x), float(y)) for x, y in xy.findall(t["start"]["text"])], "text": [], "picture": []}
            for tu in t["turns"]:
                new = {"text": [], "picture": []}
                for k in tu["calls"]:
                    try:
                        args = json.loads(k["arguments"])
                    except Exception:
                        continue
                    for kind, p in points(k["name"], args):
                        near = {s: min((np.hypot(p[0] - x, p[1] - y) for x, y in v), default=99) <= 3 for s, v in seen.items()}
                        n[kind][src_names[0] if near["text"] and not near["start"] and not near["picture"] else src_names[1] if near["text"]
                                else src_names[2] if near["start"] else src_names[3] if near["picture"] else src_names[4]] += 1
                    if k["name"] != "finish":
                        new["text" if k["name"] in TXT else "picture"] += [(float(x), float(y)) for x, y in xy.findall(k["result"])]
                for s in new:
                    seen[s] += new[s]
        print("==", d)
        for kind, c in n.items():
            tot = sum(c.values())
            print(f"  {kind:12}{tot:>4}: " + "  ".join(f"{k} {c[k]} ({100 * c[k] / tot:.0f}%)" for k in src_names))


def compare(a):
    runs = [r.split("=", 1) for r in a.runs]
    data = {}
    for name, d in runs:
        for t in trajectories(d):
            data.setdefault(t["case"]["id"], {})[name] = t
    print(f"{'':10}{'cases':>6}{'targets gone':>13}{'target items left':>18}{'fixed':>6}{'new':>5}{'off the field':>14}{'calls':>7}{'pictures':>9}{'text':>6}{'sam':>6}{'$':>7}{'s':>5}")
    for name, _ in runs:
        ts = [v[name] for v in data.values() if name in v]
        if not ts:
            continue
        n = len(ts)
        with_t = [t for t in ts if t["score"]["targets"]]
        gone = sum(all(x["left"] == 0 for x in t["score"]["targets"]) for t in with_t)
        left = sum(x["left"] for t in ts for x in t["score"]["targets"])
        of = sum(x["of"] for t in ts for x in t["score"]["targets"])
        c = collections.Counter(x["name"] for t in ts for x in t["tool_log"] if x["status"] == "ok")
        print(f"{name:10}{n:>6}{f'{gone}/{len(with_t)}':>13}{f'{left}/{of}':>18}{sum(len(t['score']['fixed']) for t in ts):>6}"
              f"{sum(len(t['score']['introduced']) for t in ts):>5}{sum(t['score']['total_before'] - t['score']['total_after'] for t in ts):>14}"
              f"{sum(v for k, v in c.items() if k not in ('apply_edit', 'finish')) / n:>7.1f}{(c['inspect_frames'] + c['zoom_in']) / n:>9.1f}"
              f"{sum(c[k] for k in TXT) / n:>6.1f}{c['run_sam'] / n:>6.1f}{sum(t['cost'] for t in ts):>7.2f}{sum(t['seconds'] for t in ts) / n:>5.0f}")
    print("\nper case: target items left, errors fixed, errors new   (" + " | ".join(n for n, _ in runs) + ")")
    for cid in sorted(data):
        row = []
        for name, _ in runs:
            t = data[cid].get(name)
            row.append("-".ljust(11) if not t else (f"{sum(x['left'] for x in t['score']['targets'])}/{sum(x['of'] for x in t['score']['targets'])} "
                                                   f"{len(t['score']['fixed']):>2} {len(t['score']['introduced']):>2}").ljust(11))
        kind = next(iter(data[cid].values()))["case"]["kind"]
        print(f"  {cid:24}{kind:11}" + " | ".join(row))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("attrib"); p.add_argument("dirs", nargs="+"); p.add_argument("-v", "--verbose", action="store_true")
    p = sub.add_parser("coords"); p.add_argument("dirs", nargs="+")
    p = sub.add_parser("compare"); p.add_argument("runs", nargs="+", help="name=dir")
    a = ap.parse_args()
    {"attrib": attrib, "coords": coords, "compare": compare}[a.cmd](a)
