"""A local HTML page of curated training rows (agentic_curate.py output), to read them before training on them: per row
its case, error kind, where it came from (teacher run, row kind student/teacher, b*, the probe curve), and the
conversation as trained (assistant turns highlighted: those carry the loss) with the pictures.

  python scripts/train/agentic_rows_page.py --dir work/agentic/sft1 [--n 40]      -> <dir>/rows.html
"""
import argparse, html, json, os, random
from collections import defaultdict
from pathlib import Path

CSS = """
:root{--bg:#fff;--fg:#1c2730;--mu:#5f6f7a;--line:#d8e0e4;--pan:#f4f7f8;--acc:#0b6e75;--tr:#fff7e0}
@media(prefers-color-scheme:dark){:root{--bg:#14191d;--fg:#e4eaed;--mu:#9aa8b1;--line:#2c373e;--pan:#1c2328;--acc:#58c4cc;--tr:#2e2a1c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 60px}h1{font-size:22px}h2{font-size:16px;margin:30px 0 6px;border-top:1px solid var(--line);padding-top:12px}
.mu{color:var(--mu)}pre{white-space:pre-wrap;word-break:break-word;font:12px/1.45 ui-monospace,monospace;margin:4px 0;background:var(--pan);border:1px solid var(--line);border-radius:4px;padding:7px 9px}
.as pre{background:var(--tr)}.role{font:12px ui-monospace,monospace;color:var(--acc);margin-top:8px}
.pics{display:flex;flex-wrap:wrap;gap:6px}.pics img{max-width:260px;height:auto;border:1px solid var(--line);border-radius:3px}
table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:3px 8px;text-align:left}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    d = a.dir.resolve()
    rows = [json.loads(l) for l in open(d / "train.jsonl")] + [json.loads(l) for l in open(d / "val.jsonl")]
    meta = [m for m in map(json.loads, open(d / "meta.jsonl")) if m["split"] == "train"] + \
           [m for m in map(json.loads, open(d / "meta.jsonl")) if m["split"] == "val"]
    by = defaultdict(list)
    for r, m in zip(rows, meta):
        by[(m["kind"], m["row_kind"])].append((r, m))
    rng = random.Random(a.seed)
    pick = []
    keys = sorted(by)
    while len(pick) < a.n and any(by.values()):
        for k in keys:
            if by[k] and len(pick) < a.n:
                pick.append(by[k].pop(rng.randrange(len(by[k]))))
    e = html.escape
    rel = lambda p: e(os.path.relpath(p, d))
    out = [f"<h1>Curated rows: {e(d.name)}</h1><div class='mu'>{len(rows)} rows; {len(pick)} shown, spread over error kind and row kind. "
           "Highlighted turns are the assistant's (trained); the rest is context. Row kind <b>student</b>: the teacher's "
           "evidence up to b*, then the student's own right decision; <b>teacher</b>: the teacher's evidence and decision "
           "(the student could not decide at any point).</div>"]
    out.append("<table><tr><th>#</th><th>case</th><th>kind</th><th>row</th><th>source</th><th>evidence calls (teacher's)</th><th>b*</th><th>curve</th></tr>")
    for n, (r, m) in enumerate(pick):
        out.append(f"<tr><td><a href='#r{n}'>{n}</a></td><td>{e(m['case'])}</td><td>{e(m['kind'])}</td><td>{m['row_kind']}</td>"
                   f"<td>{e(m['source'])}</td><td>{m['evidence_calls']} ({m['teacher_evidence_calls']})</td><td>{m['b']}</td><td>{m['curve']}</td></tr>")
    out.append("</table>")
    for n, (r, m) in enumerate(pick):
        out.append(f"<h2 id='r{n}'>{n}. {e(m['case'])} · {e(m['kind'])} · {m['row_kind']} row · {m['evidence_calls']} evidence calls "
                   f"(teacher {m['teacher_evidence_calls']}) · b* {m['b']} · curve {m['curve']}</h2>")
        imgs = iter(r["images"])
        for msg in r["messages"][1:]:
            role = msg["role"]
            text = msg.get("content") or ""
            k = text.count("<image>")
            calls = msg.get("tool_calls") or []
            cls = "as" if role == "assistant" else ""
            body = e(text.replace("<image>", ""))
            if calls:
                body += "\n" + "\n".join(e(f"→ {c['function']['name']}({c['function']['arguments']})") for c in calls)
            out.append(f"<div class='{cls}'><div class='role'>{role}</div><pre>{body}</pre>")
            if k:
                out.append("<div class='pics'>" + "".join(f"<img loading='lazy' src='{rel(next(imgs))}'>" for _ in range(k)) + "</div>")
            out.append("</div>")
    (d / "rows.html").write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
                                 f"content='width=device-width,initial-scale=1'><title>Curated rows</title><style>{CSS}</style></head>"
                                 f"<body><main>{''.join(out)}</main></body></html>")
    print(d / "rows.html")


if __name__ == "__main__":
    main()
