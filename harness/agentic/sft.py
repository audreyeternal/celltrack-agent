"""Training rows for ms-swift from agentic trajectories (2026-11-25).

A row is the conversation in the shape the chat loop (harness.agentic.loop) sends to the server with env.inline: system,
the first user turn (text, then its pictures), and per turn the assistant's text and tool calls and the tool results
with their pictures inside (ms-swift cannot take a user turn between tool results and the next assistant turn, so the
student is trained and run with pictures inside the tool results; the teachers saw them in a user turn after). The last assistant turn is the one that calls finish;
nothing after it. Reasoning is left out (the student answers without thinking). Images are <image> placeholders in
the order of the row's `images`.

  row = to_row(system, start_text, start_images, turns, tools)      turns as in trajectory.json ("content", "calls")

Rows with thinking (2026-11-28): to_row(..., thinking="low") writes each turn's recorded reasoning as its <think> block
and gives the row chat_template_kwargs {enable_thinking, reasoning_effort}, which ms-swift's qwen3_8 template reads per
row: the effort line at the head of the system prompt, and every turn's reasoning kept in the sequence. That is what
the server renders for a run with --effort low --keep-reasoning; a run without --keep-reasoning saw the earlier turns
with empty <think> blocks and is not what such a row shows. Only trajectories whose reasoning was recorded (the
student's own runs with thinking on) can make such rows: the teachers' reasoning is hidden.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _abs(p):
    p = Path(p)
    return str(p if p.is_absolute() else (ROOT / p).resolve())


def _args(a):
    if isinstance(a, str):
        try:
            return json.loads(a or "{}")
        except Exception:
            return {}
    return a or {}


def to_row(system, start_text, start_images, turns, tools, thinking=None):
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": start_text + "<image>" * len(start_images)}]
    images = [_abs(p) for p in start_images]
    for j, tr in enumerate(turns):
        calls = tr["calls"]
        ids = [f"call_{j}_{k}" for k in range(len(calls))]
        asst = {"role": "assistant", "content": (tr.get("content") or "").strip()}
        if thinking:        # the block as Qwen3.8's template writes it (an empty one for a turn without reasoning)
            asst["content"] = f"<think>\n{(tr.get('reasoning') or '').strip()}\n</think>\n\n" + asst["content"]
        if calls:
            asst["tool_calls"] = [{"id": i, "type": "function",
                                   "function": {"name": c["name"], "arguments": json.dumps(_args(c["arguments"]), ensure_ascii=False)}}
                                  for i, c in zip(ids, calls)]
        msgs.append(asst)
        if any(c["name"] == "finish" for c in calls):
            break
        for i, c in zip(ids, calls):        # pictures inside the tool result (loop.turns with env.inline)
            msgs.append({"role": "tool", "tool_call_id": i, "content": c["result"] + "<image>" * len(c["images"])})
            images += [_abs(p) for p in c["images"]]
    row = {"messages": msgs, "images": images, "tools": json.dumps(tools, ensure_ascii=False)}
    if thinking:
        row["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": thinking}
    return row


def to_openai(row):
    """The row back in the chat format the server gets (image parts in place of <image>), to compare renderings."""
    out, it = [], iter(row["images"])
    for m in row["messages"]:
        m = dict(m)
        if m["role"] in ("user", "tool") and "<image>" in m["content"]:
            parts = []
            for k, piece in enumerate(m["content"].split("<image>")):
                if k:
                    parts.append({"type": "image", "image": next(it)})
                if piece:
                    parts.append({"type": "text", "text": piece})
            m["content"] = parts
        if m["role"] == "assistant" and m["content"].startswith("<think>\n") and "\n</think>\n\n" in m["content"]:
            m["reasoning"], m["content"] = m["content"][len("<think>\n"):].split("\n</think>\n\n", 1)   # the server's field
        if m.get("tool_calls"):
            m["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])}}
                               for tc in m["tool_calls"]]
        out.append(m)
    return out
