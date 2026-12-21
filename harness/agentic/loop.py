"""The chat loop of an agentic episode, for any OpenAI-style endpoint (a local vLLM server, OpenRouter), and the text
the model starts from. The trajectory (every turn's reasoning, text, tool calls, results and picture files) is returned
for the episode's trajectory.json.

Two modes share the system prompt, the edit tool and finish:
  agent   starts from the screen's proposal and one picture, and fetches the rest with the evidence tools
  fixed   gets the standard event window up front (every frame of the event, the table of tracks) and no evidence tool
  hybrid  gets the window up front as fixed does, and has the evidence tools for what the window cannot show
  near    as hybrid, but only the flagged frame and the frames before and after it up front (three pictures, their table)

On a card whose cells divide (human.divides) the prompt also says what a division is in the tracking, the two error
kinds false division and missed division, and the first message names the mother and daughters of the flagged
tracks (DIV_*, 2026-11-26). On any other card the texts are as they were, word for word.
"""
import base64, time

from . import view as V
from .tools import schemas

SYSTEM = """You repair automatic cell tracking in microscopy movies. A segmentation model drew a mask on every cell in \
every frame, and a tracker linked the masks into tracks. A screen has flagged a place where the tracking may be wrong. \
Find out what happened there, repair the tracking if it is wrong, and stop.

The movie. {intro} {n} frames of {W} x {H} px. A cell is about {d:.0f} px across (area {a5}-{a95} px). Between \
consecutive frames a cell typically moves {med:.1f} px; 99% of steps are shorter than {p99:.1f} px. {shape}

Conventions.
- Frames are numbered 0 to {last}. Positions are pixels of the original image, x to the right and y down. Every \
picture has a ruler with these coordinates along its top and left edge. Boxes are [x0, y0, x1, y1].
- Every track has a number. A mask is outlined and labelled with the number of its track; the same number in two \
frames means the tracker says it is the same cell. The flagged tracks are outlined in cyan, all others in amber. \
Masks proposed by run_sam are magenta and are called m1, m2, ...
- You edit a private copy of the tracking. It has a version (v0 is the tracker's own), and pictures and numbers always \
show the current version.{div_conv}

What can be wrong. The tracker's errors are of {nkinds} kinds:
  break        one cell under two numbers: its track ends and a new track starts on the same cell, often after a few \
frames in which the cell has no mask
  wrong link   a number jumps from one cell to another (two cells that pass each other may exchange numbers)
  miss         a visible cell without a mask in some frames
  artifact     a mask on something that is not a cell (debris, a second outline on a cell, background)
  merge        one mask covers two or more cells
  split        one cell is covered by two or more masks (pieces){div_kinds}
They often come in chains over neighbouring frames: a cell loses its mask for two frames and comes back under a new \
number; two touching cells share one mask and one of the two tracks ends there. The screen raises many false alarms, \
so the tracker may well be right, and then the right result is to change nothing. Cells enter and leave across the \
image border, so a track that starts or ends at the border is normal.{div_border}

What counts. Every real cell has one mask in every frame in which it is visible, roughly on the cell (position \
matters, the exact outline does not), and keeps one number for as long as it is in the field. Nothing that is not a \
cell has a mask.{div_counts}

{how}{div_how}

Repair only the flagged tracks and the cells entangled with them (cells that share a mask or exchanged a number \
with them). Leave the rest of the field alone, even where it looks wrong. Do not edit on a guess: an edit that is \
wrong costs more than an error left alone. End with finish. {budget}"""

HOW_AGENT = """How to work. You decide which evidence you need and fetch it with the tools: pictures of any region \
and frame (zoom_in, inspect_frames), numbers on motion and size (inspect_motion), a track's whole life and what \
happens at its ends (inspect_lineage), tracks that could continue it (find_candidates), and a segmentation model to \
test whether there is a cell and where its outline runs (run_sam). There is no fixed order and no need to use every \
tool: a clear case takes one or two observations, a hard one more. Look at the frames you are about to change, and \
after an edit that draws or divides masks, look at the result if you are not sure of it. Before each tool call, say \
in a sentence what you want to find out."""

HOW_FIXED = """How to work. All the evidence there is comes with the first message: every frame of the flagged \
window as a picture, and a table of the tracks in it. You cannot look at anything else. Decide from that, change the \
tracking with apply_edit if it is wrong, and call finish. There is no run_sam here, so add_detection and replace_mask, \
which need one of its masks, cannot be used: a cell without a mask cannot be given one."""


HOW_HYBRID = """How to work. The first message already shows every frame of the flagged window as a picture and a \
table of the tracks in it. Often that is enough: then change the tracking with apply_edit (or leave it) and call \
finish, without any other tool. The evidence tools are for what the window cannot show, and each call costs time, so \
call one only when its answer could change what you do: where a flagged track comes from or goes to outside these \
frames (inspect_lineage, find_candidates, inspect_frames on other frames), numbers the table does not hold \
(inspect_motion), a detail too small to see (zoom_in; beyond about 6x there is nothing more to see), or whether \
there is a cell where no mask is and what its mask should be (run_sam). Do not ask again for frames you already have."""


HOW_NEAR = """How to work. The first message shows three pictures: the flagged frame, the frame before it and the \
frame after it, with a table of the tracks in them. Anything else you fetch with the tools: other frames or a closer \
look (inspect_frames, zoom_in; beyond about 6x there is nothing more to see), numbers on motion and size \
(inspect_motion), where a track comes from or goes to (inspect_lineage, find_candidates), and whether there is a \
cell where no mask is and what its mask should be (run_sam). Each call costs time: call one when its answer could \
change what you do, and do not ask again for frames you already have. A clear case needs no call at all."""


HOW_AGENT_V2 = """How to work. The first message shows the flagged region in the flagged frame and, as text, the life of \
each flagged track: where and when it starts and ends, frames without a mask, the tracks that end or start next to \
its ends, and neighbours whose masks grow or shrink there. You fetch the rest with the tools: pictures of a region \
over several frames (inspect_frames) or of a detail (zoom_in), numbers on motion and size (inspect_motion), the life \
of another track (inspect_lineage), and a segmentation model to test whether there is a cell where no mask is and \
where its outline runs (run_sam). Each call costs time: call a tool only when its answer can change what you do, and \
never fetch the same frames twice. Look at the frames you are about to change before you change them; a clear case \
needs one or two calls before the edit. apply_edit reports the changed tracks afterwards (their frames, missing \
frames, largest step), so look again only when that report shows a problem. Before each tool call, say in one \
sentence what you want to find out."""


# What a card whose cells divide adds to the system prompt (the slots div_* of SYSTEM)
DIV_CONV = """
- A division is a link between tracks, not a number that goes on: the mother's track ends in the last frame of the \
undivided cell, each of the two cells it became is a track of its own from its first frame on, and the tracking names \
the mother as that track's parent. A daughter's label carries her mother's number: 155<92 is track 155, a daughter \
of track 92."""
DIV_KINDS = """
  false division   the tracking has tracks as the daughters of a track whose cell did not divide there: it goes on as \
one cell (a "daughter" is that cell under a new number, a neighbour, debris, or a piece of a cell)
  missed division  a cell divides and the tracking does not have both cells it became as its daughters: the mother's \
number runs on into one of them, or one of them starts as a track without a mother"""
DIV_BORDER = """ A track also ends inside the field where its cell divides, and two tracks start there as its \
daughters; with those links in place that is right as it is."""
DIV_COUNTS = """ A cell that divides has one track up to its last frame as one cell and ends there; each of the two \
cells it became is a new track with that track as its mother. The frame of a division counts to within one frame."""
DIV_HOW = " The life of a track (inspect_lineage) also names its mother and its daughters in the current tracking."
DIV_HOW_FIXED = " The table also says which tracks the tracking has as mother and daughters."


PREFETCH_SENTENCE = (" and, as text, the life of each flagged track: where and when it starts and ends, frames without a mask, the tracks that end or start next to its ends, and neighbours whose masks grow or shrink there")


def system_prompt(env):
    card = env.card
    h, m = card.human, card.measured
    intro = f"{h['modality'].capitalize()} time-lapse of {h['cell_type']} ({h['instrument']}). " + \
            ("These cells divide." if h.get("divides") else "These cells do not divide, so no track has a mother or daughters.")
    div = bool(h.get("divides"))
    if div and h.get("division"):        # what a division looks like in this movie (the card's own words)
        intro += " " + h["division"].strip()
    if h.get("artifacts"):
        intro += " " + h["artifacts"].strip()
    shape = ("Shapes change quickly from frame to frame and are weak evidence of identity; position and direction of "
             "motion over several frames are better." if h.get("shape_stable") is False else "")
    budget = (f"You have at most {env.max_calls} apply_edit calls before finish." if env.mode == "fixed"
              else f"You have at most {env.max_calls} tool calls before finish.")
    text = SYSTEM.format(intro=intro, n=card.n_frames, W=m["image_shape"][1], H=m["image_shape"][0], d=card.diameter,
                         a5=m["cell_area_px"]["p5"], a95=m["cell_area_px"]["p95"], med=m["step_px"]["median"],
                         p99=m["step_px"]["p99"], shape=shape, last=card.n_frames - 1,
                         how=HOW_AGENT_V2 if (env.mode == "agent" and env.version >= 2) else
                         {"agent": HOW_AGENT, "fixed": HOW_FIXED, "hybrid": HOW_HYBRID, "near": HOW_NEAR}[env.mode], budget=budget,
                         nkinds="eight" if div else "six", div_conv=DIV_CONV if div else "", div_kinds=DIV_KINDS if div else "",
                         div_border=DIV_BORDER if div else "", div_counts=DIV_COUNTS if div else "",
                         div_how=(DIV_HOW_FIXED if env.mode == "fixed" else DIV_HOW) if div else "")
    if getattr(env, "no_prefetch", False):
        text = text.replace(" ".join(PREFETCH_SENTENCE.split()), "").replace("flagged frame . You", "flagged frame. You")
    text = _ablate(text, env)
    if getattr(env, "visual_verify", False):
        text = text.replace(
            "apply_edit reports the changed tracks afterwards (their frames, missing frames, largest step), so look again only when that report shows a problem.",
            "apply_edit reports the changed tracks and returns pictures of the edited frames (with the frame before and after, changed tracks in distinct colours); check those pictures before calling finish, and if a mask is poorly placed or two cells exchanged numbers, undo or fix it."
        )
    return text


REPORT_SENTENCE = (" apply_edit reports the changed tracks afterwards (their frames, missing frames, largest step), so look "
                   "again only when that report shows a problem.")
NO_SAM = (" There is no run_sam here, so add_detection and replace_mask, which need one of its masks, cannot be used: a cell "
          "without a mask cannot be given one.")


def _ablate(text, env):
    """The system prompt without what an ablation took away (Env.dropped, Env.no_report): the sentence that lists the
    tools is written again from the tools that are left, so the prompt names nothing the model cannot call."""
    drop = set(getattr(env, "dropped", ()) or ())
    if getattr(env, "no_report", False):
        assert REPORT_SENTENCE in text
        text = text.replace(REPORT_SENTENCE, "")
    if not drop:
        return text
    old = ("You fetch the rest with the tools: pictures of a region over several frames (inspect_frames) or of a detail "
           "(zoom_in), numbers on motion and size (inspect_motion), the life of another track (inspect_lineage), and a "
           "segmentation model to test whether there is a cell where no mask is and where its outline runs (run_sam). Each "
           "call costs time: call a tool only when its answer can change what you do, and never fetch the same frames twice. "
           "Look at the frames you are about to change before you change them; a clear case needs one or two calls before "
           "the edit.")
    assert old in text
    parts = [(n, t) for n, t in [
        ("inspect_frames", "pictures of a region over several frames (inspect_frames)"),
        ("zoom_in", "a picture of a detail (zoom_in)"),
        ("inspect_motion", "numbers on motion and size (inspect_motion)"),
        ("inspect_lineage", "the life of another track (inspect_lineage)"),
        ("run_sam", "a segmentation model to test whether there is a cell where no mask is and where its outline runs (run_sam)")]
        if n not in drop]
    if parts:
        names = [t for _, t in parts]
        new = ("You fetch the rest with the tools: " + (", ".join(names[:-1]) + ", and " + names[-1] if len(names) > 1 else names[0])
               + ". Each call costs time: call a tool only when its answer can change what you do, and never fetch the same "
               "frames twice." + (" Look at the frames you are about to change before you change them; a clear case needs one "
                                  "or two calls before the edit." if {"inspect_frames", "zoom_in"} - drop else ""))
    else:
        new = "There is nothing else to look at: decide from that, change the tracking with apply_edit if it is wrong, and call finish."
        text = text.replace(" Before each tool call, say in one sentence what you want to find out.", "")
    text = text.replace(old, new)
    if "run_sam" in drop:
        text = text.replace(" Masks proposed by run_sam are magenta and are called m1, m2, ...", "")
        text = text.replace(new, new + NO_SAM)
    if "inspect_lineage" in drop:
        text = text.replace(DIV_HOW, "")
    return text


def tools_of(env):
    """The tool schemas of this episode (those an ablation dropped left out)."""
    drop = set(getattr(env, "dropped", ()) or ())
    return [t for t in schemas(env.mode, env.version, env.s.divides) if t["function"]["name"] not in drop]


def _kin(s, i, form):
    """form filled with "daughter of track 92" and/or "mother of tracks 155 and 156" for track i, "" when it has no kin
    or the cells do not divide."""
    if not s.divides:
        return ""
    m, k = s.parent.get(i), s.kids(i)
    t = ([f"daughter of track {m}"] if m is not None else []) + \
        ([f"mother of track{'s' * (len(k) > 1)} {' and '.join(map(str, k))}"] if k else [])
    return form.format(" and the ".join(t)) if t else ""


def proposal(env):
    """The screen's alarm in words: the flagged tracks, where and when, the guessed kind and partner."""
    c, s = env.case, env.s
    x0, y0, x1, y1 = env.region()
    lines = [f"The screen flagged track{'s' * (len(env.focus) > 1)} {', '.join(map(str, env.focus))} around frame {c['t']} "
             f"(suspect frames {c['frames'][0]}-{c['frames'][1]}, region x {x0}-{x1}, y {y0}-{y1})."]
    for i in env.focus:
        fr = s.tracks().get(i)
        if not fr:
            continue
        pb, pe = s.pos(i, fr[0]), s.pos(i, fr[-1])
        lines.append(f"- track {i}: frames {fr[0]}-{fr[-1]}; starts at ({pb[0]:.0f},{pb[1]:.0f}), ends at ({pe[0]:.0f},{pe[1]:.0f})."
                     + _kin(s, i, " The tracking has it as a {}."))
    for al in c.get("alarms") or []:
        ev = al.get("evidence") or {}
        what = "starts" if "start" in ev else "ends" if "end" in ev else "is flagged"
        partner = ev.get("likely the same cell as track")
        kin = ""
        if s.divides:
            if partner is not None and s.parent0.get(al["id"]) == partner:
                partner = None        # the tracker's mother of this track (the endpoint queue passes her): no guess of the screen
            m, k = s.parent.get(al["id"]), s.kids(al["id"])
            if what == "starts" and m is not None:
                sis = [x for x in s.kids(m) if x != al["id"]]
                kin = f"; the tracking has it as a daughter of track {m}" + (f" (with track {', '.join(map(str, sis))})" if sis else "")
            elif what == "ends" and k:
                kin = f"; the tracking has track{'s' * (len(k) > 1)} {' and '.join(map(str, k))} as its daughter{'s' * (len(k) > 1)}"
        lines.append(f"- alarm: track {al['id']} {what} in frame {al['t']} at ({al['yx'][1]:.0f},{al['yx'][0]:.0f}); the screen's guess "
                     f"of what is wrong there: {' or '.join(al.get('reasons') or ['unknown'])}"
                     + (f"; it rates track {partner} as possibly the same cell" if partner else "") + kin + ".")
    lines.append("The screen's guesses of the kind are right about three times in four, and some alarms are false.")
    return "\n".join(lines)


def first_message(env):
    """-> (text, [images]) of the first user turn."""
    c, s = env.case, env.s
    box = env.region()
    if env.mode == "agent":
        img, _ = V.view(s, c["t"], box, 768, focus=env.focus, title=f"frame {c['t']} | x {box[0]}-{box[2]}, y {box[1]}-{box[3]} | tracking v0")
        text = proposal(env) + f"\n\nThe picture shows the flagged region in frame {c['t']}."
        if env.version >= 2 and not getattr(env, "no_prefetch", False):
            lives = [env._lineage_v2(i) for i in env.focus if s.tracks().get(i)]
            text += "\n\nThe life of the flagged track" + ("s" if len(lives) > 1 else "") + ":\n" + "\n\n".join(lives)
        return text, [img]
    frames = list(range(c["frames"][0], c["frames"][1] + 1))
    if env.mode == "near":     # the flagged frame with one frame on each side
        frames = [f for f in (c["t"] - 1, c["t"], c["t"] + 1) if 0 <= f < s.n]
    imgs = [V.view(s, f, box, 640, focus=env.focus, title=f"frame {f} | x {box[0]}-{box[2]}, y {box[1]}-{box[3]} | tracking v0")[0] for f in frames]
    ids = sorted({i for f in frames for i, v in s.fs[f].items() if box[0] <= v[1] <= box[2] and box[1] <= v[0] <= box[3]})
    rows = []
    for i in ids:
        fr = s.frames_of(i)
        cells = [f"f{f} ({s.pos(i, f)[0]:.0f},{s.pos(i, f)[1]:.0f}) {s.pos(i, f)[2]}" for f in frames if s.pos(i, f)]
        rows.append(f"- track {i} (whole life: frames {fr[0]}-{fr[-1]}{_kin(s, i, '; {}')}): " + "; ".join(cells))
    return (proposal(env) + f"\n\nThe pictures show the flagged region in frames {frames[0]} to {frames[-1]}, one per frame, in order."
            "\n\nTracks with a mask centred in the region (frame (x,y) area in px):\n" + "\n".join(rows)), imgs


def data_url(path):
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


def picture_message(pend):
    """The user turn that carries the pictures of a turn's tool results: [(obs id, path)] in order."""
    content = [{"type": "text", "text": "Pictures of the results above, in order:"}]
    for k, (obs, p) in enumerate(pend):
        content += [{"type": "text", "text": f"{obs}, picture {sum(1 for o, _ in pend[:k] if o == obs) + 1}:"},
                    {"type": "image_url", "image_url": {"url": data_url(p)}}]
    return {"role": "user", "content": content}


NUDGE = "Go on: call a tool, or call finish when you are done."


def messages_of(traj, upto, inline=False, reasoning=False):
    """The chat messages of a recorded trajectory as the model saw them before turn `upto` (reasoning left out); with
    inline, the pictures inside the tool results (the student's format) instead of a user turn after them. reasoning:
    each turn's reasoning goes into its message, as loop.turns sends it back with keep_reasoning."""
    msgs = [{"role": "system", "content": traj["system"]},
            {"role": "user", "content": [{"type": "text", "text": traj["start"]["text"]}]
             + [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in traj["start"]["images"]]}]
    for tr in traj["turns"][:upto]:
        asst = {"role": "assistant", "content": tr["content"] or ""}
        ids = [f"call_{tr['turn']}_{k}" for k in range(len(tr["calls"]))]
        if tr["calls"]:
            asst["tool_calls"] = [{"id": i, "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                  for i, c in zip(ids, tr["calls"])]
        if reasoning and tr.get("reasoning"):
            asst["reasoning"] = tr["reasoning"]
        msgs.append(asst)
        if not tr["calls"]:
            msgs.append({"role": "user", "content": NUDGE})
            continue
        pend = []
        for i, c in zip(ids, tr["calls"]):
            if inline and c["images"]:
                msgs.append({"role": "tool", "tool_call_id": i, "content": [{"type": "text", "text": c["result"]}]
                             + [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in c["images"]]})
                continue
            msgs.append({"role": "tool", "tool_call_id": i, "content": c["result"]})
            pend += [(c["result"].split(" |")[0].lstrip("["), p) for p in c["images"]]
        if pend:
            msgs.append(picture_message(pend))
    return msgs


def run(client, model, env, extra_body=None, max_tokens=16000, temperature=None, max_turns=60, log=None, seed=None,
        keep_reasoning=False, think_retry=0):
    """One episode -> trajectory dict. The env holds the state, which the caller scores afterwards."""
    tools = tools_of(env)
    text, imgs = first_message(env)
    paths = [env.save(im, f"start_{k}") for k, im in enumerate(imgs)]
    sysm = system_prompt(env)
    msgs = [{"role": "system", "content": sysm},
            {"role": "user", "content": [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in paths]}]
    traj = {"model": model, "mode": env.mode, "system": sysm, "start": {"text": text, "images": paths}, "turns": [],
            "usage": {"in": 0, "out": 0, "cached": 0, "reasoning": 0}, "cost": 0.0, "status": "running"}
    return turns(client, model, env, msgs, tools, traj, extra_body, max_tokens, temperature, max_turns, log, seed, keep_reasoning,
                 think_retry)


def turns(client, model, env, msgs, tools, traj, extra_body=None, max_tokens=16000, temperature=None, max_turns=60, log=None,
          seed=None, keep_reasoning=False, think_retry=0):
    """The turn loop from the given messages on: ask, run the tool calls, until finish (traj is filled in place).
    keep_reasoning (2026-11-28): each turn's reasoning goes back to the server with the history (vLLM's message field
    `reasoning`, which Qwen3.8's template writes into that turn's <think> block). Without it the earlier turns come back
    with text and tool calls only and the template gives them an empty <think> block: every run before this date.
    think_retry N (2026-12-11, for a local server that takes chat_template_kwargs): a turn that the token limit cut
    before it made a call is asked once more with thinking off and N tokens. The cut answer is recorded in the
    trajectory (retry: "thinking off") but not sent back: neither its reasoning nor a nudge enters the history.
    Qwen4 at thinking low thinks to the limit in one turn of some episodes (52 of 647 test episodes of its SFT model,
    90 after DPO) and then goes on from 32000 tokens of its own doubts, three times over, to no_finish."""
    nudges, t0 = 0, time.time()
    retry_off = False       # the next request repeats a cut turn with thinking off
    can_retry = bool(think_retry) and bool(((extra_body or {}).get("chat_template_kwargs") or {}).get("enable_thinking"))
    if keep_reasoning:
        traj["keep_reasoning"] = True
    if can_retry:
        traj["think_retry"] = think_retry
    for turn in range(max_turns):
        req = dict(model=model, messages=msgs, tools=tools, max_tokens=think_retry if retry_off else max_tokens)
        if temperature is not None:
            req["temperature"] = temperature
        if seed is not None:
            req["seed"] = int(seed) * 1000 + turn
        if extra_body:
            req["extra_body"] = {**extra_body, "chat_template_kwargs": {"enable_thinking": False}} if retry_off else extra_body
        try:
            r = client.chat.completions.create(**req)
        except Exception as ex:
            traj["status"], traj["error"] = "api_error", f"{type(ex).__name__}: {ex}"[:2000]
            break
        u = r.usage
        if u is not None:
            traj["usage"]["in"] += u.prompt_tokens or 0
            traj["usage"]["out"] += u.completion_tokens or 0
            det = getattr(u, "prompt_tokens_details", None)
            traj["usage"]["cached"] += int(getattr(det, "cached_tokens", 0) or 0) if det else 0
            cdet = getattr(u, "completion_tokens_details", None)
            traj["usage"]["reasoning"] += int(getattr(cdet, "reasoning_tokens", 0) or 0) if cdet else 0
            cost = getattr(u, "cost", None) or (getattr(u, "model_extra", None) or {}).get("cost")
            traj["cost"] += float(cost or 0)
        if not r.choices:
            err = (getattr(r, "model_extra", None) or {}).get("error")      # OpenRouter puts a provider's refusal here
            traj["status"], traj["error"] = "api_error", "no choices in the response" + (f": {err}"[:2000] if err else "")
            break
        m = r.choices[0].message
        extra = getattr(m, "model_extra", None) or {}
        reasoning = extra.get("reasoning") or extra.get("reasoning_content") or getattr(m, "reasoning_content", None) or ""
        tcs = list(m.tool_calls or [])
        was_retry, retry_off = retry_off, False
        cut = can_retry and not was_retry and not tcs and r.choices[0].finish_reason == "length"
        asst = {"role": "assistant", "content": m.content or ""}
        if tcs:
            asst["tool_calls"] = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in tcs]
        if extra.get("reasoning_details"):     # Gemini's thought signatures have to come back with the tool calls
            asst["reasoning_details"] = extra["reasoning_details"]
        if keep_reasoning and reasoning:
            asst["reasoning"] = reasoning
        if not cut:
            msgs.append(asst)
        rec = {"turn": turn, "reasoning": reasoning, "content": m.content or "", "calls": [], "finish_reason": r.choices[0].finish_reason,
               "t": round(time.time() - t0, 1)}
        if u is not None:       # this turn's own prompt and answer: with keep_reasoning, in + out of the last turn is the
            rec["usage"] = {"in": u.prompt_tokens or 0, "out": u.completion_tokens or 0}      # length of the episode as a row
        if getattr(r, "service_tier", None):       # the tier that served this turn (OpenRouter reports it)
            rec["service_tier"] = r.service_tier
        if was_retry:
            rec["thinking"] = "off"
        traj["turns"].append(rec)
        if cut:
            rec["retry"] = "thinking off"
            retry_off = True
            continue
        if not tcs:
            nudges += 1
            if nudges > 2:
                traj["status"] = "no_finish"
                break
            msgs.append({"role": "user", "content": NUDGE})
            continue
        pend = []
        for tc in tcs:
            res, pics = env.call(tc.function.name, tc.function.arguments)
            rec["calls"].append({"name": tc.function.name, "arguments": tc.function.arguments, "result": res, "images": pics})
            if getattr(env, "inline", False) and pics:       # the student's format (harness.agentic.sft): pictures in the tool result
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": [{"type": "text", "text": res}]
                             + [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in pics]})
                continue
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": res})
            pend += [(res.split(" |")[0].lstrip("["), p) for p in pics]
            if log:
                log(f"  {env.case['id']} turn {turn}: {tc.function.name} {tc.function.arguments[:160]}")
        if env.finished:
            traj["status"] = "finished"
            break
        if pend:      # a tool message carries text only: the pictures follow as a user turn
            msgs.append(picture_message(pend))
    else:
        traj["status"] = "max_turns"
    traj["finish"] = env.finished
    traj["calls"] = env.calls
    traj["seconds"] = round(time.time() - t0, 1)
    traj["version"] = env.s.version
    traj["edits"] = [l for c in env.s.commits for l in c["log"]]
    return traj
