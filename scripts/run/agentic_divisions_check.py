"""Checks of how the agentic harness handles cell divisions.

  check     asserts, no model and no SAM2 needed:
            - the one-frame rule of harness.agentic.score on made-up movies: a division dated one frame early or late
              is no error, two frames is; a daughter without her mother is a missed division; a daughter whose number
              changes right after her first frame is a break, not a missed division;
            - the parent table of harness.agentic.state on a sequence whose cells divide (default jens_niemannf):
              set_parent, clear_parent, what link_tracks / unlink / swap_identities / delete_detection do to it, the
              commit that is refused while a mother goes on beside her daughter, undo, bake and reload;
            - the scores of the same edits on the reference's divisions of that sequence.
  snapshot  everything a model reads on the first --n cases of each kind of a case set (system prompt, tool schemas,
            first message, tool texts, picture hashes, the results and scores of a few edits) as one JSON. Run before
            and after a change of the harness and compare the two files: on cards whose cells do not divide a change
            that is about divisions must leave the file as it was.

  apart     the start of a whole-well run (<out>/live, as scripts/run/agentic_compose.py reads it) in which divisions
            of the tracker are taken apart, to see whether a model puts them back; a made-up tracking, not a
            tracker's. --take M:none (both daughters of track M lose their mother), M:D (M's number runs on into
            daughter D, the other daughter has no mother), M:-D (daughter D loses her mother, her sister keeps her)

  python scripts/run/agentic_divisions_check.py check
  python scripts/run/agentic_divisions_check.py snapshot --cases work/agentic/eval2/cases.json --out <dir>
"""
import argparse, hashlib, inspect, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.agentic import loop, score as S
from harness.agentic.state import State, EditError
from harness.agentic.tools import Env, schemas
from harness.eval import taxonomy as T
from scripts.run import agentic_probe as P

N, B = 12, 6          # frames of the made-up movie, first frame of the daughters in its reference


def _blob(a, cy, cx, r, v):
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    a[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = v


def _movie(b, ids, late="one mask"):
    """A cell (ids[0]) that is two cells (ids[1], ids[2]) from frame b on, and a bystander (9). late: what a tracking
    that still has one cell draws where the reference has two: one mask on both, or a mask "on one daughter"."""
    M, D1, D2 = ids
    out = []
    for f in range(N):
        a = np.zeros((80, 80), np.int32)
        _blob(a, 60, 60, 8, 9)
        if f >= b:
            _blob(a, 30, 22, 9, D1); _blob(a, 30, 38, 9, D2)
        elif f >= B and late == "on one daughter":
            _blob(a, 30, 22, 9, M)
        else:
            _blob(a, 30, 30, 13, M)
        out.append(a)
    return out


def check_one_frame():
    ref = _movie(B, (1, 2, 3))
    skip = S.division_frames([(1, 0, B - 1, 0), (2, B, N - 1, 1), (3, B, N - 1, 1), (9, 0, N - 1, 0)])
    assert skip == {B - 1: {1}, B: {2, 3}}, skip

    def errors(trk, par):
        found = [T.frame_findings(f, trk[f], ref[f]) for f in range(N)]
        res = T.classify_findings(found, {2: 1, 3: 1}, par, skip=skip)
        return sorted(e[0] for e in res["seg"] + res["link"])
    for late in ("one mask", "on one daughter"):
        for dt in (-1, 0, 1):
            e = errors(_movie(B + dt, (11, 12, 13), late), {12: 11, 13: 11})
            assert e == [], (late, dt, e)
        for dt in (-2, 2):
            e = errors(_movie(B + dt, (11, 12, 13), late), {12: 11, 13: 11})
            assert e, (late, dt)
    assert errors(_movie(B, (11, 11, 13)), {}) == ["missed division"]                       # the mother's number runs on
    trk = _movie(B, (11, 12, 13))                         # the division right, a daughter's number changes after her first frame:
    for f in range(B + 1, N):                             # her first frame is evidence, so this is a break and the division stands
        trk[f][trk[f] == 12] = 14
    assert errors(trk, {12: 11, 13: 11}) == ["break"], errors(trk, {12: 11, 13: 11})
    assert errors(_movie(B, (11, 12, 13)), {}) == ["missed division", "missed division"]    # two tracks without a mother
    assert errors(_movie(B, (11, 12, 13)), {12: 11}) == ["missed division"]
    print("one-frame rule: a division dated -1, 0, +1 has no error, -2 and +2 have; daughters without a mother are missed divisions")


def check_state(well):
    card = P.card_of(well)
    assert card.human.get("divides"), f"{well}: the card's cells do not divide"
    found, base = P.base_of(well)
    ref_parent, trk_parent, _ = S.lineage(card)
    st = State(card)
    assert st.parent == st.parent0 and st.parent, "the tracker's parent table"
    names = lambda v: [t["function"]["name"] for t in schemas("agent", v, True)]
    enum = lambda t: t["function"]["parameters"]["properties"]["edits"]["items"]["properties"]["operation"]["enum"]
    for v in (1, 2):
        ed, plain = schemas("agent", v, True)[-2], schemas("agent", v)[-2]
        assert "set_parent" in enum(ed) and "set_parent" not in enum(plain) and "parent" not in json.dumps(schemas("agent", v))
        assert names(v) == [t["function"]["name"] for t in schemas("agent", v)]

    def introduced(edits):
        st.commit(edits)
        sc = S.diff(found, base, st)
        st.undo()
        return sorted(e[0] for e in sc["introduced"]), sorted(e[0] for e in sc["fixed"])
    # a tracker division with two daughters and no other kin
    m = next(m for m in sorted(set(st.parent.values())) if len(st.kids(m)) == 2 and m not in st.parent and not any(st.kids(k) for k in st.kids(m)))
    d1, d2 = st.kids(m)
    last = card.n_frames - 1
    try:                                                    # the mother linked on, the other still her daughter
        st.commit([{"operation": "link_tracks", "source_track": m, "target_track": d1}])
        raise AssertionError("a mother going on beside her daughter was committed")
    except EditError as ex:
        assert "Nothing was applied" in str(ex) and st.version == 0 and st.parent == st.parent0
    st.commit([{"operation": "link_tracks", "source_track": m, "target_track": d1}, {"operation": "clear_parent", "track_id": d2}])
    assert d1 not in st.tracks() and d1 not in st.parent and d2 not in st.parent and st.kids(m) == []
    st.undo()
    assert st.parent == st.parent0 and st.version == 0
    st.commit([{"operation": "link_tracks", "source_track": m, "target_track": d1},
               {"operation": "delete_detection", "track_id": d2, "start_frame": 0, "end_frame": last}])
    assert d2 not in st.parent and "is gone" in st.commits[-1]["log"][-1]
    st.undo()
    st.commit([{"operation": "clear_parent", "track_id": d1}])
    assert st.kids(m) == [d2] and any(l.startswith("note: ") for l in st.commits[-1]["log"])
    st.commit([{"operation": "set_parent", "track_id": d1, "parent_track": m}])
    assert st.parent == st.parent0 and st.version == 2
    st.undo(); st.undo()
    for bad in ({"operation": "set_parent", "track_id": m, "parent_track": d1},      # the mother does not end first
                {"operation": "clear_parent", "track_id": m}):                        # nobody's daughter
        try:
            st.commit([bad])
            raise AssertionError(f"committed: {bad}")
        except EditError:
            pass
    fr = st.frames_of(m)
    if len(fr) > 1:                                         # the daughters go with the end of the track
        st.commit([{"operation": "unlink", "track_id": m, "frame": fr[-1]}])
        new = st.next_id - 1
        assert st.kids(m) == [] and st.kids(new) == [d1, d2]
        st.undo()
    other = next(i for i, f in st.tracks().items() if f[0] <= fr[0] and f[-1] > st.frames_of(d1)[0] and i not in st.parent and not st.kids(i))
    try:                                                    # the other track's tail gets m's daughters, and goes on
        st.commit([{"operation": "swap_identities", "track_a": m, "track_b": other, "frame": fr[-1]}])
        assert st.kids(other) == [d1, d2] and st.kids(m) == []
        st.undo()
    except EditError as ex:
        raise AssertionError(f"swap refused: {ex}")
    assert st.parent == st.parent0
    print(f"{well}: parent table follows link_tracks, unlink, swap_identities, delete_detection; half-said divisions are refused; undo restores it")

    # the reference's divisions the tracker has: taking them apart must cost, in the score
    real = {}
    for d, p in ref_parent.items():
        obs = base["clean"].get(d)
        if obs and trk_parent.get(obs[0][1]) is not None:
            real.setdefault(trk_parent[obs[0][1]], set()).add(obs[0][1])
    real = {m: sorted(k) for m, k in real.items() if len(k) == 2 and sorted(k) == st.kids(m)}
    for m, (d1, d2) in real.items():
        assert introduced([{"operation": "clear_parent", "track_id": d1}, {"operation": "clear_parent", "track_id": d2}])[0] == ["missed division"] * 2
        assert introduced([{"operation": "link_tracks", "source_track": m, "target_track": d1},
                           {"operation": "clear_parent", "track_id": d2}])[0] == ["missed division"]
    false = [e for e in base["link"] if e[0] == "false division"]
    for _, r, f1, f2, t1, t2, _g in false:
        edits = [{"operation": "link_tracks", "source_track": t1, "target_track": t2}] + \
                [{"operation": "clear_parent", "track_id": x} for x in st.kids(t1) if x != t2]
        assert "false division" in introduced(edits)[1], (t1, t2)
    print(f"{well}: {len(real)} reference divisions the tracker has (taking one apart is 1-2 missed divisions), "
          f"{len(false)} false divisions of the tracker (linking the mother on removes each)")

    # whole-well run: the table is baked with the frames and read back
    tmp = Path(tempfile.mkdtemp(prefix="agentic_div_"))
    try:
        sw = State(card, live_dir=tmp / "live")
        d = sorted(sw.parent)[0]
        m = sw.parent[d]
        sw.commit([{"operation": "clear_parent", "track_id": d}])
        sw.bake()
        again = State(card, live_dir=tmp / "live")
        assert d not in again.parent and len(again.parent) == len(sw.parent0) - 1 and again.version == 0
        again.commit([{"operation": "set_parent", "track_id": d, "parent_track": m}])
        again.bake()
        assert State(card, live_dir=tmp / "live").parent == sw.parent0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{well}: bake writes the parent table, a new State on the same live_dir reads it back")


def check(a):
    check_one_frame()
    check_state(a.well)
    print("all checks passed")


def snapshot(a):
    import cv2
    cases = json.loads(a.cases.read_text())
    want = {}
    for c in cases:
        if len(want.setdefault(c["kind"], [])) < a.n:
            want[c["kind"]].append(c)
    h = lambda im: hashlib.sha1(cv2.imencode(".png", im)[1].tobytes()).hexdigest()[:16]
    res = {}
    for kind, cs in sorted(want.items()):
        for c in cs:
            card = P.card_of(c["well"])
            for mode, ver in (("agent", 2), ("agent", 1), ("fixed", 2)):
                st = State(card)
                env = Env(c, st, a.out / "img" / c["id"] / f"{mode}{ver}", mode=mode, version=ver)
                kw = {"divides": bool(card.human.get("divides"))} if "divides" in inspect.signature(schemas).parameters else {}
                text, imgs = loop.first_message(env)
                r = {"system": loop.system_prompt(env), "tools": schemas(mode, ver, **kw), "first": text, "first_imgs": [h(i) for i in imgs]}
                if mode == "agent":
                    i, t, last = c["focus"][0], c["t"], card.n_frames - 1
                    calls = [("inspect_lineage", {"track_id": i}),
                             ("inspect_frames", {"start_frame": max(0, t - 2), "end_frame": min(last, t + 2), "track_id": i}),
                             ("zoom_in", {"frame": t, "bbox": [c["crop"][1], c["crop"][0], c["crop"][3], c["crop"][2]]}),
                             ("inspect_motion", {"track_ids": c["focus"][:4], "start_frame": max(0, t - 5), "end_frame": min(last, t + 5)})]
                    fr = st.frames_of(i)
                    if len(fr) > 3:
                        calls += [("apply_edit", {"edits": [{"operation": "unlink", "track_id": i, "frame": fr[len(fr) // 2]}]}),
                                  ("inspect_lineage", {"track_id": i}),
                                  ("apply_edit", {"edits": [{"operation": "delete_detection", "track_id": i, "frame": fr[0]}]}),
                                  ("apply_edit", {"edits": [{"operation": "set_parent", "track_id": i, "parent_track": i}]}),
                                  ("apply_edit", {"edits": [{"operation": "nonsense"}]})]
                    r["calls"] = []
                    for name, args in calls:
                        txt, pics = env.call(name, args)
                        r["calls"].append([name, txt, [hashlib.sha1(open(p, "rb").read()).hexdigest()[:16] for p in pics]])
                    found, base = P.base_of(c["well"])
                    sc = S.diff(found, base, st)
                    ia = sc.pop("items_after")
                    sc["targets"] = [list(S.target_left(tg, ia, found)) for tg in c["targets"]]
                    r["score"] = sc
                res[f"{c['id']}|{mode}{ver}"] = r
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "snapshot.json").write_text(json.dumps(res, indent=1, default=str, sort_keys=True))
    print(f"{len(res)} snapshots -> {a.out / 'snapshot.json'}")


def apart(a):
    card = P.card_of(a.well)
    live = a.out / "live"
    if live.exists():
        raise SystemExit(f"{live} exists already")
    st = State(card, live_dir=live)
    for spec in a.take:
        m, how = spec.split(":")
        m, kids = int(m), st.kids(int(m))
        assert len(kids) == 2, f"track {m} has daughters {kids}"
        if how == "none":
            edits = [{"operation": "clear_parent", "track_id": k} for k in kids]
        elif how.startswith("-"):
            assert int(how[1:]) in kids
            edits = [{"operation": "clear_parent", "track_id": int(how[1:])}]
        else:
            d = int(how)
            assert d in kids
            edits = [{"operation": "clear_parent", "track_id": next(k for k in kids if k != d)},
                     {"operation": "link_tracks", "source_track": m, "target_track": d}]
        print(f"{spec}: " + " | ".join(st.commit(edits)))
    found, base = P.base_of(a.well)
    sc = S.diff(found, base, st)                 # what taking them apart costs, before the edits become the start
    frames = st.bake()
    made = sorted(e[0] for e in sc["introduced"])
    print(f"{len(frames)} frames changed; parents {len(st.parent0)} -> {len(st.parent)}; errors {sc['total_before']} -> "
          f"{sc['total_after']}, new: {made}")
    (a.out / "apart.json").write_text(json.dumps({"well": a.well, "take": a.take, "frames": sorted(frames), "introduced": made,
                                                  "errors": [sc["total_before"], sc["total_after"]]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("--well", default="jens_niemannf")
    p = sub.add_parser("snapshot"); p.add_argument("--cases", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=2, help="cases of each kind")
    p = sub.add_parser("apart"); p.add_argument("--well", default="jens_niemannf"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--take", nargs="+", required=True, help="M:none | M:D | M:-D (see above)")
    a = ap.parse_args()
    {"check": check, "snapshot": snapshot, "apart": apart}[a.cmd](a)
