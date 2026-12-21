"""Trajectories of an agentic probe as one local HTML page: per case, every run's episode turn by turn (what the model
said, each tool call with its result and the pictures it got back), with the outcome on the whole field.

  python scripts/run/agentic_page.py --dir work/agentic/probe1          -> <dir>/trajectories.html (pictures by relative path)
"""
import argparse, html, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run.agentic_probe import outcome

CSS = """
:root{--bg:#fff;--fg:#1c2730;--mu:#5f6f7a;--line:#d8e0e4;--pan:#f4f7f8;--ok:#1a7f4b;--bad:#b3402e;--mid:#9a6b00;--acc:#0b6e75}
@media(prefers-color-scheme:dark){:root{--bg:#14191d;--fg:#e4eaed;--mu:#9aa8b1;--line:#2c373e;--pan:#1c2328;--ok:#55c38a;--bad:#ef8672;--mid:#e0b04a;--acc:#58c4cc}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 60px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 6px;border-top:1px solid var(--line);padding-top:14px}
.mu{color:var(--mu)}table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border-bottom:1px solid var(--line);padding:4px 9px;text-align:left;vertical-align:top}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}.mid{color:var(--mid);font-weight:600}
details{border:1px solid var(--line);border-radius:6px;margin:6px 0;background:var(--pan)}summary{cursor:pointer;padding:7px 10px}
details>div{padding:4px 12px 12px}pre{white-space:pre-wrap;word-break:break-word;font:12px/1.45 ui-monospace,monospace;margin:4px 0;background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:7px 9px}
.call{font:12.5px ui-monospace,monospace;color:var(--acc);margin-top:10px}.say{margin:10px 0 2px}.think{color:var(--mu);font-size:12.5px;white-space:pre-wrap}
.pics{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0}.pics img{max-width:330px;height:auto;border:1px solid var(--line);border-radius:3px}
.pics img.wide{max-width:100%}nav{font-size:13px;margin:8px 0 0}nav a{color:var(--acc);margin-right:10px;text-decoration:none}
"""


def cls(o):
    return "ok" if o.startswith(("fixed", "left alone")) and "+" not in o else "bad" if o.startswith(("not fixed", "damaged", "error")) else "mid"


def episode(t, rel):
    e = html.escape
    o = outcome(t)
    sc, fin = t.get("score") or {}, t.get("finish") or {}
    tools = {}
    for l in t.get("tool_log", []):
        tools[l["name"]] = tools.get(l["name"], 0) + 1
    head = (f"<b>{e(t['model'])}</b> · {t['mode']} · <span class='{cls(o)}'>{e(o)}</span> · {e(str(fin.get('decision')))}"
            f" (confidence {fin.get('confidence')}) · {t['calls']} calls · {t['seconds']:.0f} s · ${t['cost']:.2f}"
            f" · errors {sc.get('total_before')} → {sc.get('total_after')}")
    out = [f"<details><summary>{head}</summary><div>"]
    out.append("<div class='mu'>tools: " + (", ".join(f"{k} ×{v}" for k, v in tools.items()) or "none") + "</div>")
    if sc.get("fixed") or sc.get("introduced"):
        f = lambda ev: f"{ev[0]} f{ev[1]}-{ev[2]}" + (f" at ({ev[3][0]:.0f},{ev[3][1]:.0f})" if ev[3] else "")
        out.append("<div>fixed: " + (e("; ".join(f(x) for x in sc["fixed"])) or "nothing") + "<br>introduced: <span class='" +
                   ("bad" if sc["introduced"] else "mu") + "'>" + (e("; ".join(f(x) for x in sc["introduced"])) or "nothing") + "</span></div>")
    if fin.get("summary"):
        out.append(f"<div class='say'><b>Summary:</b> {e(fin['summary'])}</div>")
    if t.get("error"):
        out.append(f"<pre>{e(t['error'])}</pre>")
    out.append(f"<div class='call'>first message</div><pre>{e(t['start']['text'])}</pre><div class='pics'>" +
               "".join(f"<img loading='lazy' src='{rel(p)}'>" for p in t["start"]["images"]) + "</div>")
    for tr in t["turns"]:
        if tr.get("reasoning"):
            out.append(f"<details><summary class='mu'>reasoning, turn {tr['turn']}</summary><div class='think'>{e(tr['reasoning'])}</div></details>")
        if tr.get("content"):
            out.append(f"<div class='say'>{e(tr['content'])}</div>")
        for c in tr["calls"]:
            out.append(f"<div class='call'>{e(c['name'])}({e(c['arguments'])})</div><pre>{e(c['result'])}</pre>")
            if c["images"]:
                out.append("<div class='pics'>" + "".join(f"<img loading='lazy' class='{'wide' if len(c['images']) < 3 else ''}' src='{rel(p)}'>" for p in c["images"]) + "</div>")
    out.append("</div></details>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    d = a.dir.resolve()
    cases = json.loads((d / "cases.json").read_text())
    runs = sorted(p.parent for p in d.glob("*/run.json"))
    rel = lambda p: html.escape(str(Path(p).resolve().relative_to(d)))
    e = html.escape
    body = [f"<h1>Agentic probe: {e(d.name)}</h1><div class='mu'>{len(cases)} cases, runs: {', '.join(r.name for r in runs)}. "
            "Outcome = what the whole-field error count says about the case's target error after the episode's edits.</div>"]
    body.append("<table><tr><th>case</th><th>kind</th>" + "".join(f"<th>{e(r.name)}</th>" for r in runs) + "</tr>")
    ts = {r.name: {p.parent.name: json.loads(p.read_text()) for p in r.glob("*/trajectory.json")} for r in runs}
    for c in cases:
        cells = []
        for r in runs:
            t = ts[r.name].get(c["id"])
            if t and t["status"] == "api_error":
                t = None
            o = outcome(t) if t else "-"
            n = f" <span class='mu'>({t['calls']})</span>" if t else ""
            cells.append(f"<td class='{cls(o) if t else 'mu'}'>{e(o)}{n}</td>")
        body.append(f"<tr><td><a href='#{c['id']}'>{c['id']}</a></td><td>{c['kind']}</td>{''.join(cells)}</tr>")
    body.append("</table>")
    for c in cases:
        tg = "; ".join(f"{t['kind']} frames {t['first']}-{t['last']} at ({t['x']:.0f},{t['y']:.0f}), tracks {t['ids']}" + (f", gap {t['gap']}" if t.get("gap") else "") for t in c["targets"])
        body.append(f"<h2 id='{c['id']}'>{c['id']} · {c['kind']}</h2><div class='mu'>flagged tracks {c['focus']}, frames {c['frames'][0]}-{c['frames'][1]}; "
                    f"screen's guess: {', '.join(c['screen_kinds'] or [])}; true error: {e(tg) or 'none on the flagged tracks (false alarm)'}; "
                    f"other errors in the window: {c['n_other']}</div>")
        for r in runs:
            t = ts[r.name].get(c["id"])
            if t and t["status"] != "api_error":
                body.append(episode(t, rel))
    (d / "trajectories.html").write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                                         f"<title>Agentic probe {e(d.name)}</title><style>{CSS}</style></head><body><main>{''.join(body)}</main></body></html>")
    print(d / "trajectories.html")


if __name__ == "__main__":
    main()
