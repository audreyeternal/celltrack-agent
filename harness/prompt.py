"""Event-level model input (L0): the prompt text, one labelled image per window frame, and the view_frame tool."""
import hashlib, random
import cv2, numpy as np
from . import config as cfg
from . import render as R
from .data import FnSeg, render_root, seg_of, track_parents
from .model import Built, VIEW_FRAME_TOOL, budget_line, view_frame_range



FOCUS_COLOUR = (255, 220, 0)  # cyan, BGR


PROMPT = """{budget}

{intro} Typical movement between consecutive frames is about {med} of the panel width, and 99% of moves are shorter \
than {p99}.

You see the same region in {n} consecutive frames, t{lo:+d} to t{hi:+d} (one image per frame, in order). An \
automatic tracker segmented every frame and linked the masks into tracks. Each mask is outlined and labelled \
with the letter of its track; a letter in two frames means the tracker says it is the same cell.{context}

{flag} Segmentation errors often come in chains across neighbouring frames: a mask that covers only part of \
a cell, one mask covering two touching cells, a cell with no mask for a frame or two, a cell split into \
two masks, a mask on debris, and the tracker then giving a cell's letter to its neighbour.

Masks per track (area in pixels of the original image, centre normalized to the panel; a single cell is about \
{cell_size}):
{table}

For every real cell whose masks do NOT follow exactly one letter through the frames where it is visible, \
give one string with one token per frame, t{lo:+d} to t{hi:+d}, separated by spaces:
  A      the cell is the mask of track A
  A*     the mask of track A covers only part of this cell
  A+B    the cell is covered by two masks (fragments of one cell)
  ?      the cell is visible but has no mask (missed)
  -      the cell is not in the region
The same letter in two cells in one frame means that mask covers both cells (merged). Cells the tracker \
follows correctly (one letter throughout) can be left out; an empty list is a normal answer. A mask that is \
not a cell at all (debris, a duplicate or ghost outline) goes under "spurious" with the frames where it \
should be removed, as offsets from t; do not make up a cell for it.{short} {shape}{division}
{boxes}
{views}

Think it through, then output only the JSON object, with no text after it:
{{"cells": [{{"masks": "A A A* C C C C C", {box_example}"confidence": 0.0, "note": "what went wrong"}}], "spurious": [{{"mask": "K", "frames": [0], "confidence": 0.0}}], "reason": "short visual justification"}}"""


BOXES = """
Where the outlines do not show a cell's true extent (a missed cell, a partial mask, a cell in pieces, a mask \
shared with another cell, or an outline that cuts off part of the cell or reaches into a neighbour), also give \
"boxes" for that cell: a tight box around the whole cell in each frame where its outline is wrong, and only \
there, as {"+1": [x0, y0, x1, y1]} with the frame offset from t and the corners as fractions of the panel width \
(x to the right, y down, as the centres in the table). Look-only frames may be boxed too. A cell that follows \
one letter but whose outline is clearly wrong may be listed with its letters and boxes as well.
"""


VIEWS = ("Every frame is already shown above. You may call view_frame(offset, bbox, zoom) at most {nv} times in total, "
         "only to zoom into a detail such as a mask boundary or a faint cell (offset relative to frame t, {vlo} to +{vhi}).")


FLAG = ("An automatic screen flagged track{s} {focus} here (outlined in cyan; the others in amber). The screen raises "
        "many false alarms, so the tracker may well be right everywhere. Decide what happened to the flagged tracks "
        "and the cells they touch; change other cells only when the images leave no doubt.")


FLAG_TRACK = ("An automatic screen flagged track{s} {focus} here (outlined in cyan; the others in amber). The screen "
              "raises many false alarms, so the tracker may well be right. Decide what happened to the flagged track{s} "
              "only: list the cells of track{s} {focus} and the cells they merge with or split from, and leave every other "
              "cell out, even where its outline looks wrong; it was not flagged.")


CONT = ("This window continues an earlier decision in the same region. Frames t{a:+d} to t{b:+d} are already "
        "corrected: their outlines and letters follow the real cells as decided before, so treat them as settled and "
        "follow the cells into the {way} frames, especially track{s} {focus} (outlined in cyan), whose story was not "
        "finished at the edge of the earlier window. List only the cells of those tracks and the cells they merge with or "
        "split from; leave every other cell out, it was not flagged. Give tokens for all frames, including the settled ones.")


PLAN = ("This window continues an earlier decision in the same region. Frames t{a:+d} to t{b:+d} are already "
        "corrected: their outlines and letters follow the real cells as decided before, so treat them as settled. An "
        "automatic screen flagged track{s} {focus} in the later frames as well (outlined in cyan; the others in amber). The "
        "screen raises many false alarms, so the tracker may well be right. Decide what happened to the flagged track{s} "
        "only: list the cells of track{s} {focus} and the cells they merge with or split from, and leave every other cell "
        "out, even where its outline looks wrong; it was not flagged. Give tokens for all frames, including the settled ones.")


CONTEXT = ("\n\nAround these, {k} look-only frames of the same region are shown as well, {where}, each placed in time "
           "order among the images. They are about the time a cell needs to move its own diameter apart, so they show which "
           "masks move together: pieces of one cell stay together over such a time, two cells that only touch drift apart. "
           "Their outlines are the tracker's masks, lettered only for tracks of the window. Give no tokens for them.")


DIVISION = ("""A division is written as rows of its own: the mother's row ends where the daughters appear ("-" from \
that frame on), and each daughter's row begins in that frame and names the mother with "mother", the number of the \
mother's row in "cells" counted from 1: {"masks": "A A A - - - - -"}, {"masks": "- - - A A A A A", "mother": 1}, \
{"masks": "- - - B B B B B", "mother": 1}. A mother without a mask in her last frames gets "?" there. In the table, \
"daughter of A" marks a track the tracker linked to track A as its daughter. {LEFT_OUT} A listed row is the cell's whole \
story in these frames: a listed cell without "mother" is no daughter, and a listed cell that no row names as mother \
does not divide, whatever the tracker linked. So a division of the tracker that did not happen is corrected by listing \
what did: a cell that simply goes on as one row with its letters, a neighbour taken for a daughter as a row without \
"mother", debris or a fragment under "spurious".""")
# what to do with a division the tracker has right (policy answer.divisions): leave it out (changed, the default), or
# write it out like any other, so that the answer confirms it (stated)
DIVISION_LEFT_OUT = {
    "changed": "A division the tracker made, with the right daughters and right masks, can be left out like any cell "
               "it follows correctly.",
    "stated": "Write out every division of a flagged track, also one the tracker made with the right daughters and "
              "right masks: its rows then repeat the tracker's letters, the mother's row and the daughters' rows with "
              "\"mother\". A real division is never left out and never written as one cell going on.",
}


# the division screen's rating of each division the table shows (policy prompt.division_screen; the scores are
# <workspace>/division_screen.json, {tracker parent: P(real)}, written by scripts/ctc/division_screen.py)
SCREEN = ("A screen that looks only at sizes, positions and brightness, not at the images, rates how likely each division "
          "the tracker made here is real, from 0 to 1: {items}. It is right about four times in five, so weigh it against "
          "what you see.")
_screen = {}


def screen_scores():
    """{tracker parent label: P(real)} of the active card's sequence, {} when no screen was run on it. The file is
    <workspace>/division_screen.json, or the one policy prompt.division_screen_file names (division_screen2.json: the
    screen fit on every training collection)."""
    import json
    f = cfg.card().workspace / cfg.policy().get("prompt.division_screen_file", "division_screen.json")
    if f not in _screen:
        _screen[f] = {int(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}
    return _screen[f]


SHORT_TRACKS = (" Here a track that exists for only one or two frames is usually a fragment of a neighbouring cell (A+B) "
                "or debris (spurious), rarely a cell of its own.")


def priors():
    """The dataset-specific sentences of the prompt, from the card's facts and the policy."""
    card, pol = cfg.card(), cfg.policy()
    h = card.human
    intro = f"{h['modality'].capitalize()} time-lapse of {h['cell_type']} ({h['instrument']}). " + \
            ("These cells divide." if h.get("divides") else "These cells do not divide.")
    division = ""
    if h.get("divides"):  # how to write a division, and what one looks like in this movie (card human.division)
        division = "\n\n" + DIVISION.replace("{LEFT_OUT}", DIVISION_LEFT_OUT[pol.get("answer.divisions", "changed")]) + \
                   (" " + h["division"].strip() if h.get("division") else "")
    if h.get("artifacts"):  # what a person saw in this movie that is not a cell (card human.artifacts; no card had it before 2026-11-09)
        intro += " " + h["artifacts"].strip()
    a = card.measured["cell_area_px"]
    shape = "Check positions and directions of motion over several frames" + (
        ": shapes change quickly and are weak evidence of identity." if h.get("shape_stable") is False else ".")
    return {"intro": intro, "cell_size": card.legacy.get("cell_area_text") or f"{a['p5']}-{a['p95']} px",
            "short": SHORT_TRACKS if pol.get("prompt.short_tracks_are_fragments") else "", "shape": shape,
            "division": division}


def motion():
    """Median and 99th percentile step of a cell between frames, px (the card's measurement)."""
    s = cfg.card().measured["step_px"]
    return {"median": s["median"], "p99": s["p99"]}


def context_frames(frames):
    """Look-only frames beyond each window edge, spaced on the time scale of motion (prompt.context_*)."""
    reach, step = cfg.policy().frames("prompt.context_reach"), cfg.policy().frames("prompt.context_step")
    return [f for k in range(reach // step, 0, -1) for f in [frames[0] - k * step] if f >= 0] + \
           [f for k in range(1, reach // step + 1) for f in [frames[-1] + k * step] if f < cfg.card().n_frames]


def meta_of(e, mot=None):
    """The renderer's item metadata for an event window (what view_frame needs to show other frames)."""
    card = cfg.card()
    return {"item_id": e["id"], "dataset": card.dataset, "sequence": card.sequence, "frame": e["t"], "crop_yxyx": e["crop"],
            "n_frames": card.n_frames, "context_frames": cfg.policy().get("prompt.context_frames"), "motion_px": mot or motion(),
            "_harness_source_data_root": str(render_root(card))}


def build(e, mot, fn=None, settled=None, side=None, nv=2, budget=8192, parents=None):
    """fn: corrected labels per frame for a continuation window; settled: its (first, last) settled frame; parents:
    {label: its mother's label} of the labels shown (default: the tracker's lineage for a root window of a movie whose
    cells divide, none otherwise)."""
    t = e["t"]
    frames = list(range(e["frames"][0], e["frames"][1] + 1))
    card = cfg.card()
    if parents is None:
        parents = track_parents() if card.human.get("divides") and not fn else {}
    meta = meta_of(e, mot)
    seg = FnSeg(fn) if fn else seg_of(e["crop"])
    labels = sorted({int(l) for f in frames for l in np.unique(seg(f)) if l})
    rng = random.Random(int(hashlib.sha256(e["id"].encode()).hexdigest()[:12], 16))
    order = labels[:]; rng.shuffle(order)
    # A..Z, AA..ZZ, AAA..ZZZ, and on for a window with more than 78 tracks (dense movies)
    alpha = [chr(65 + i) * k for k in range(1, max(3, -(-len(order) // 26)) + 1) for i in range(26)]
    letter = {l: alpha[i] for i, l in enumerate(order)}
    rows = []
    for l in sorted(labels, key=lambda l: (len(letter[l]), letter[l])):
        cells = [f"t{f - t:+d} {s[0]} ({s[1][0]:.2f},{s[1][1]:.2f})" for f in frames for s in [seg.stats(f, l)] if s]
        kin = f" (daughter of {letter[parents[l]]})" if parents.get(l) in letter else ""
        rows.append(f"- {letter[l]}{kin}: " + "; ".join(cells))
    context = context_frames(frames)
    images = []
    for f in sorted(frames + context):
        image, mask = R.load_frame(meta, f)
        if fn:
            mask = cv2.resize(seg(f).astype(np.int32), (R.PANEL_SIZE, R.PANEL_SIZE), interpolation=cv2.INTER_NEAREST)
        panel = R.Panel(image, mask, {l: letter[l] for l in labels if (mask == l).any()})
        canvas = R.draw_outlines(panel, R.SOURCE_COLOUR)
        if f in context:  # masks of tracks outside the window: outlined, no letter
            other = np.isin(mask, list(panel.display), invert=True) & (mask > 0)
            cs, _ = cv2.findContours(other.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, cs, -1, R.SOURCE_COLOUR, 1, cv2.LINE_AA)
        for l in e["focus"]:
            cs, _ = cv2.findContours((mask == l).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, cs, -1, FOCUS_COLOUR, 2, cv2.LINE_AA)
        R.draw_labels(canvas, panel)
        images.append(np.vstack([R.header(canvas.shape[1], f"frame t{f - t:+d}" + (" (look only)" if f in context else "")), canvas]))
    side_px = float(e["crop"][2] - e["crop"][0])
    vlo, vhi = view_frame_range(meta)
    focus = [letter[l] for l in e["focus"] if l in letter]
    s_ = "s" if len(focus) > 1 else ""
    flag = (PLAN.format(a=settled[0] - t, b=settled[1] - t, s=s_, focus=", ".join(focus)) if settled and e.get("planned") else
            CONT.format(a=settled[0] - t, b=settled[1] - t, way="later" if side == "after" else "earlier", s=s_, focus=", ".join(focus))
            if settled else (FLAG_TRACK if cfg.policy().get("answer.scope", "window") == "track" else FLAG).format(s=s_, focus=", ".join(focus)))
    pri = priors()
    if card.human.get("divides") and cfg.policy().get("prompt.division_screen", False):
        kids, score = {}, screen_scores()
        for l in labels:
            if parents.get(l) in letter:
                kids.setdefault(parents[l], []).append(letter[l])
        items = [f"{letter[m]} into {' and '.join(sorted(ds, key=lambda x: (len(x), x)))} {score[m]:.2f}"
                 for m, ds in sorted(kids.items(), key=lambda kv: (len(letter[kv[0]]), letter[kv[0]])) if len(ds) >= 2 and m in score]
        if items:
            pri["division"] += " " + SCREEN.format(items="; ".join(items))
    text = PROMPT.format(budget=budget_line(budget), med=f"{mot['median'] / side_px:.1%}", p99=f"{mot['p99'] / side_px:.1%}",
                         n=len(frames), lo=frames[0] - t, hi=frames[-1] - t, table="\n".join(rows), vlo=vlo, vhi=vhi, flag=flag,
                         views=VIEWS.format(nv=nv, vlo=vlo, vhi=vhi) if nv else "Every frame is already shown above.",
                         boxes=BOXES if cfg.policy().get("prompt.boxes", False) else "",
                         box_example='"boxes": {"+2": [0.41, 0.30, 0.55, 0.47]}, ' if cfg.policy().get("prompt.boxes", False) else "",
                         context=CONTEXT.format(k=len(context), where=", ".join(f"t{f - t:+d}" for f in context)) if context else "",
                         **pri)
    built = Built(text=text, images=images, tools=[VIEW_FRAME_TOOL], meta=meta, task="track_window")
    return built, {"frames": frames, "letter": {str(k): v for k, v in letter.items()}}
