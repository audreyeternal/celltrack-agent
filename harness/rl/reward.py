"""Reward of one answer to one event window, from the harness's scoring (centroid + identity errors against the
reference, harness.eval.score.track_errors): what the answer fixed minus what it introduced, over the errors
the window had. Invalid output (no JSON object with a "cells" list) gets -1.

  r = reward(text, meta)   meta: card, t, frames, crop, focus_letters, letter (as scripts/train/teach_chain.py writes them);
                           a continuation window (scripts/train/teach_chain.py) adds settled and prev, the chain's earlier
                           rows: it is scored on the labels those left, with the answer scoped as the harness applies it
"""
import json
from .. import config as cfg
from ..answer import apply, corrected, scoped
from ..chain import motion_check, replay
from ..data import seg_of, FnSeg
from ..eval.score import track_errors, same
from ..model import last_json

INVALID = -1.0
W_INTRODUCED = 1.0


def valid(ans):
    return isinstance(ans, dict) and isinstance(ans.get("cells"), list) and \
        all(isinstance(c, dict) and isinstance(c.get("masks"), str) for c in ans["cells"]) and \
        isinstance(ans.get("spurious", []), list)


def errors_after(ans, meta):
    """(before, after) error lists of the window with the answer applied, as score.py does for a single window."""
    card = cfg.card()
    if str(card.path) != meta["card"]:
        cfg.use(meta["card"], str(cfg.policy().path))
    frames = list(range(meta["frames"][0], meta["frames"][1] + 1))
    crop = meta["crop"]
    letter = json.loads(meta["letter"]) if isinstance(meta["letter"], str) else meta["letter"]
    prev = meta.get("prev") or []
    if isinstance(prev, str):
        prev = json.loads(prev)
    row = {"answer": ans, "frames": frames, "crop": crop, "letter": letter, "t": meta["t"],
           "focus_letters": meta.get("focus_letters") or [], "settled": meta.get("settled")}
    raw = seg_of(crop)
    if prev:  # a continuation: on the labels the earlier answers left, changing only the cells it was opened for
        base, _, _, _ = replay(prev, crop, meta["t"])
        seg, ans = FnSeg(base), scoped(row)
    else:
        base = seg = raw
    out, _, ext = apply(ans, row, seg, meta["t"])
    fn = corrected(base, out, ext, frames)
    labels = {f: fn(f) for f in frames}
    if not prev and cfg.policy().get("apply.motion_check"):
        mc = motion_check(row, seg, labels)
        if mc and not mc["accept"]:
            labels = {f: seg(f) for f in frames}
    cb = track_errors(frames, crop, {f: base(f) for f in frames} if prev else None)
    ca = track_errors(frames, crop, labels)
    return cb, ca


def reward(text, meta):
    ans = last_json(text or "")
    if not valid(ans):
        return INVALID, {"valid": False}
    try:
        cb, ca = errors_after(ans, meta)
    except Exception as ex:  # an answer the harness cannot apply is as bad as no answer
        return INVALID, {"valid": False, "error": repr(ex)}
    fixed = sum(1 for s in cb if not same(s, ca))
    introduced = sum(1 for s in ca if not same(s, cb))
    r = (fixed - W_INTRODUCED * introduced) / max(len(cb), 2)
    return max(-1.5, min(1.0, r)), {"valid": True, "before": len(cb), "after": len(ca), "fixed": fixed, "introduced": introduced}
