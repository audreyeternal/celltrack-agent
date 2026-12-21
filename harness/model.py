"""The model call (L0): the request for a window (Built: prompt text, one image per frame, the view_frame tool),
the Chat Completions call with its tool turns and output budget, parsing the final JSON and reading what the
provider billed. The call mirrors the benchmark runner's (celltrack-bench, imported from a patched copy until
2026-11-04): one cumulative output budget with a reserve for the answer, a warning at 80%, every tool result
before the images it returns, a runaway guard on tool calls."""
import base64, hashlib, json, re
from dataclasses import dataclass, field

import cv2

from . import render as R

TOOL_CALL_SAFETY_CAP = 40  # runaway guard on tool calls; harness.chain sets it to the policy's max_views

VIEW_FRAME_TOOL = {
    "type": "function",
    "name": "view_frame",
    "description": "Return the same region in another frame of the sequence, unannotated.",
    "parameters": {
        "type": "object",
        "properties": {
            "offset": {"type": "integer", "description": "frame offset from frame t: 0 = frame t, 1 = frame t+1, -2 = two frames before t"},
            "bbox": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "optional [x0, y0, x1, y1] normalized 0.0-1.0 sub-region; omit for the whole panel",
            },
            "zoom": {"type": "number", "description": "optional magnification of the sub-region, 1.0-4.0"},
        },
        "required": ["offset"],
        "additionalProperties": False,
    },
}


@dataclass
class Built:
    """Everything one call needs for one window."""
    text: str
    images: list
    tools: list
    meta: dict = field(default_factory=dict)  # harness.prompt.meta_of: what view_frame needs to show other frames
    task: str = ""


def budget_line(total):
    return (f"Output budget: you have {total} output tokens in total for this item, counting your "
            f"reasoning and every tool-calling turn, not just the final answer. Spend them so that the "
            f"JSON answer still fits. You will be told when 20% remains.")


def view_frame_range(meta):
    """Allowed view_frame offsets; (0, 1) means no context frames and no tool."""
    k = int(meta.get("context_frames") or 0)
    if not k:
        return 0, 1
    frame, n = int(meta["frame"]), int(meta.get("n_frames") or 10**9)
    return max(-k, -frame), min(k + 1, n - 1 - frame)


def _view_frame(built, args):
    meta = built.meta
    lo, hi = view_frame_range(meta)
    try:
        offset = int(args.get("offset"))
    except (TypeError, ValueError):
        return f"view_frame failed: offset must be an integer from {lo} to {hi}", None
    if not lo <= offset <= hi:
        return f"view_frame failed: offset {offset} is outside {lo}..{hi}", None
    frame = int(meta["frame"]) + offset
    image, mask = R.load_frame(meta, frame)
    panel = R.Panel(image, mask, {})
    note = f"Frame t{offset:+d} (sequence frame {frame})."
    if args.get("bbox"):
        try:
            image = R.crop_region(panel, args["bbox"], float(args.get("zoom", 2.0)))
        except Exception as exc:  # a malformed request is information for the model, not a crash
            return f"view_frame failed: {exc}", None
        note += f" Showing bbox {args['bbox']} at zoom {args.get('zoom', 2.0)}."
    return note, image


def run_tool(built, name, arguments):
    """Execute a tool call. Returns (text for the model, image or None)."""
    args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    if name == "view_frame":
        return _view_frame(built, args)
    return f"unknown tool {name}", None


def png_data_url(image):
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def store_image(image, images_dir):
    """Write an image once, keyed by content hash; return the hash."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encode failed")
    blob = buf.tobytes()
    sha = hashlib.sha256(blob).hexdigest()[:24]
    path = images_dir / f"{sha}.png"
    if not path.exists():
        path.write_bytes(blob)
    return sha


def _plain(value):
    """Best-effort JSON view of an SDK object, so raw responses survive in the trace."""
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:
            pass
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def chat_tools(tools):
    """Responses-style tool dicts -> Chat Completions' nested {"function": {...}} form."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("parameters", {})}} for t in tools]


def _turn_policy(remaining, answer_reserve, tools_available, force_final):
    """Per-turn token cap and whether tools may be offered: the final answer's reserve stays outside every
    tool-enabled turn's cap (a reasoning model can spend the whole budget before its first tool call) and is
    released when the tools are withdrawn."""
    offer_tools = tools_available and not force_final and remaining >= answer_reserve + 256
    max_tokens = remaining - answer_reserve if offer_tools else remaining
    return max(1, max_tokens), offer_tools


def call_once_chat(client, built, args, images_dir):
    """One window through Chat Completions (vLLM, OpenRouter): images ride as image_url parts; each tool call is
    answered with a tool message, then one user message carries every image returned that turn (a tool message
    may only carry text, and a tool message after a user message is invalid in strict chat templates);
    truncation is finish_reason "length". args: model, output_budget, answer_reserve, temperature, top_p,
    chat_template_kwargs, extra_body (JSON strings or None)."""
    content = [{"type": "text", "text": built.text}]
    prompt_image_shas = [store_image(image, images_dir) for image in built.images]
    for image in built.images:
        content.append({"type": "image_url", "image_url": {"url": png_data_url(image)}})
    messages = [{"role": "user", "content": content}]

    tool_calls = 0
    tool_log = []
    usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    text = ""
    truncated = False
    budget = int(args.output_budget)
    warned = False
    budget_exhausted = False
    force_final = False
    recovered_incomplete_turns = 0
    extra_body = {}
    if args.chat_template_kwargs:
        extra_body["chat_template_kwargs"] = json.loads(args.chat_template_kwargs)
    if args.extra_body:
        extra_body.update(json.loads(args.extra_body))
    trace = {"prompt_text": built.text, "prompt_image_shas": prompt_image_shas,
             "tools_offered": [t["name"] for t in built.tools], "turns": []}

    for _ in range(TOOL_CALL_SAFETY_CAP + 1):
        remaining = budget - usage["output_tokens"]
        if remaining <= 0:
            budget_exhausted = True
            break
        max_tokens, offer_tools = _turn_policy(remaining, args.answer_reserve,
                                               bool(built.tools) and tool_calls < TOOL_CALL_SAFETY_CAP, force_final)
        request = {"model": args.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": args.temperature, "top_p": args.top_p}
        if offer_tools:
            request["tools"] = chat_tools(built.tools)
        if extra_body:
            request["extra_body"] = extra_body

        response = client.chat.completions.create(**request)
        choice = response.choices[0]
        message = choice.message
        finish = getattr(choice, "finish_reason", None)
        u = getattr(response, "usage", None)
        if u is not None:
            usage["input_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
            usage["output_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
            details = getattr(u, "completion_tokens_details", None)
            if details is not None:
                usage["reasoning_tokens"] += int(getattr(details, "reasoning_tokens", 0) or 0)

        calls = list(getattr(message, "tool_calls", None) or [])
        text = (getattr(message, "content", "") or "").strip()
        reasoning = getattr(message, "reasoning_content", None)
        trace["turns"].append({
            "raw_output": _plain(message), "usage": _plain(u), "status": finish,
            "incomplete_details": None, "output_text": text,
            "reasoning_content": reasoning,
            "output_tokens_cumulative": usage["output_tokens"],
            "budget_remaining": budget - usage["output_tokens"],
            "n_function_calls": len(calls),
        })
        if not calls and finish == "length" and offer_tools and budget - usage["output_tokens"] > 0:
            recovered_incomplete_turns += 1
            force_final = True
            messages.append({"role": "assistant", "content": message.content or ""})
            messages.append({"role": "user",
                             "content": "The bounded inspection turn has ended. Output the final JSON object now; no tools remain."})
            continue
        if not calls:
            truncated = finish == "length"
            break

        messages.append({
            "role": "assistant", "content": message.content or "",
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in calls],
        })
        pending_images = []
        for call in calls:
            if tool_calls >= TOOL_CALL_SAFETY_CAP:
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": "Runaway-loop guard reached. Answer now with the JSON object."})
                continue
            tool_calls += 1
            note, image = run_tool(built, call.function.name, call.function.arguments)
            sha = store_image(image, images_dir) if image is not None else None
            tool_log.append({"name": call.function.name, "arguments": call.function.arguments,
                             "ok": image is not None, "note": note, "returned_image_sha": sha})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": note})
            if image is not None:
                pending_images.append(image)
        if pending_images:
            messages.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_data_url(im)}} for im in pending_images]})

        if finish == "length":
            recovered_incomplete_turns += 1
            force_final = True
        if budget - usage["output_tokens"] <= args.answer_reserve:
            force_final = True
        if force_final:
            messages.append({"role": "user",
                             "content": "Inspection is complete. Output the final JSON object now; no tools remain."})

        used = usage["output_tokens"]
        if not warned and used >= 0.8 * budget:
            warned = True
            pct = max(0, round(100 * (budget - used) / budget))
            messages.append({"role": "user", "content": [{"type": "text", "text":
                f"You have used {used} of your {budget} output tokens; about {pct}% remains. "
                f"Stop inspecting and output the final JSON answer now."}]})
            trace["budget_warning_at"] = used

    return {"text": text, "tool_calls": tool_calls, "tool_log": tool_log, "usage": usage,
            "hit_safety_cap": tool_calls >= TOOL_CALL_SAFETY_CAP,
            "truncated": truncated, "budget_exhausted": budget_exhausted,
            "budget_warned": warned,
            "recovered_incomplete_turns": recovered_incomplete_turns,
            "trace": trace}


def last_json(text):
    text = re.sub(r"\s*```\s*$", "", text or "")     # some models close the answer with a code fence
    for m in re.finditer(r"\{", text):
        try:
            return json.loads(text[m.start():])
        except json.JSONDecodeError:
            continue


def billed(res):
    """What OpenRouter reports it charged (usage.cost of every turn), or None."""
    c = [((t.get("usage") or {}).get("cost")) for t in res.get("trace", {}).get("turns", [])]
    return round(sum(float(x) for x in c if x is not None), 4) if any(x is not None for x in c) else None
