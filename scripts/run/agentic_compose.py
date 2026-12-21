"""Whole-well run of the agentic harness (2026-11-26): every event of a well's error screen, one episode after another
on ONE shared tracking, so that the composition is the run itself and no vote is needed.

Why not the ILP composition (harness.eval.compose): an agentic episode edits wherever its evidence leads, not only in
its event's window (GPT-6.2 Sol on the 173 test cases: 43% of the errors it fixed and 41% of those it made lie outside
the window), and neighbouring episodes repair the same errors (27% of the distinct fixes were made by 2-5 episodes).

  run       events in order (--order time: by flagged frame; score: the strongest alarm first). Before each episode
            its alarms are looked up in the current tracking: the tracker's mask of the alarm is followed to the
            track that now covers more than half of it, and the alarm stands while that track still starts (or ends)
            in that frame. An event none of whose alarms stands is skipped ("resolved"), as is one whose standing alarms
            all were in an earlier episode ("examined"); --no-skip runs every event. The episode sees the current
            tracking under the current track ids, starting at v0; its edits are then written to <out>/live and
            the next episode starts from them. Resumable from <out>/ledger.jsonl; an episode the endpoint cut short is
            taken back and the run stops, to be started again.
  finish    the whole tracking in CTC layout (<out>/SEG, <out>/TRA) and <out>/summary.json (also at the end of run)

Parallel (2026-11-27, --workers N; 1 = the serial run above, same order). On the dense wells the event windows
overlap almost everywhere (01_A3c: 1030 events, crops ~250 px in 800 x 1280 px, 7 frames), so keeping the time
order between overlapping events allows only ~3x; letting them run in any order but never two at once allows ~25x
with 32 workers (simulated on the screens). So:
  - a free worker takes the first event in order whose window (crop +- --pad-xy px, frames +- --pad-t) and flagged
    tracks overlap no running episode's; its skip check and current ids are taken right then;
  - the episode works on a snapshot of live/ (hard links: live frames are only ever replaced, never written in place)
    and the shared frame stats, so other episodes' merges do not change what it sees. With --scratch <local folder>
    the links are made on that disk, from a copy of live/ kept there (below);
  - when it ends it is merged three-way: the pixels it changed (its result against its snapshot) are written into the
    current frames, its new track ids get fresh numbers, its division-table changes are applied. Merging is refused
    (a conflict) when the pixels it changed were changed by another merge since its snapshot, or when a track it
    touched (pixels or divisions) was touched by one: then it is run again from the current tracking (its attempt
    kept as episodes/<id>.conflict<k>); after --max-conflicts it waits until nothing else runs. Across 173 test
    episodes, pairs of events whose windows overlap touched a common track in 30%, other pairs in 0.6%.
  --scratch (2026-12-12): a snapshot is one link and later one removal for each frame in live/ (about 890 file
  operations an episode on a 445-frame movie, against 19 files the episode itself writes), made one after another in
  the main thread. On the NFS share they take 1 ms each on a good day. On the evening of 2026-12-12 the file server
  answered in 13 to 130 ms, a snapshot then cost its movie 10 s and more, 30 movies side by side ran 60 to 130
  events a minute where 450 had run in the afternoon, and the cards stood idle. With --scratch the snapshots are
  linked on a local disk from a copy of live/ that every merge keeps up to date. <out>/live stays the tracking a
  run resumes from and is written as before, the copy is made anew at every start (live/ is ~5 MB a movie).
  With N = 1 the merge writes exactly what State.bake() wrote. With N > 1 the order of merges depends on timing, so
  two runs differ even with a deterministic server.

With a reference, finish scores the final tracking. --episode-score also scores every episode as it is merged, on the
whole field against the tracking it started from (fixed / introduced), and the targets against the tracker; written
down only, it never decides anything. Off by default since 2026-11-30: it costs ~1.5 s a merge in the main thread, and
its forked process pool (harness/parallel.py) can deadlock when forked while episode threads run (01_A2c, 2026-11-30).

Divisions (2026-11-26): on a card whose cells divide the shared tracking has a parent table beside its frames
(<out>/live/parents.json, State.parent; it starts as the tracker's), finish writes it into TRA/man_track.txt, and
the scores count false and missed divisions (harness.agentic.score.classify).

  python scripts/run/agentic_compose.py run --well 01_A1c --out work/agentic/compose/01_A1c_<name> \\
      --model qwen3.8-27b --endpoint http://127.0.0.1:8000/v1 --harness 2 --max-calls 16 --no-thinking --inline
  python scripts/run/agentic_compose.py finish --well 01_A1c --out work/agentic/compose/01_A1c_<name>
"""
import argparse, json, os, random, shutil, sys, threading, time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import numpy as np, tifffile
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.agentic import loop, score as S
from harness.agentic.state import State
from harness.agentic.tools import Env
from harness.data import frame_stats, stats
from harness.eval import taxonomy as T
from harness.parallel import pmap
from scripts.run.agentic_cases import events_with_targets
from scripts.run.agentic_probe import CACHE, card_of, client_of

PARTNER = "likely the same cell as track"


def log(s):
    print(time.strftime("%H:%M:%S ") + s.lstrip(), flush=True)


class Well:
    """The shared tracking of one well, the tracker's tracks for following alarms, and (with a reference) the
    findings of the current tracking."""

    def __init__(self, well, out, scratch=None):
        self.card = card_of(well)
        self.state = State(self.card, live_dir=out / "live")
        self.mirror = scratch / "live" if scratch else None     # live/ once more on a local disk: what snapshots link to
        fs = frame_stats(self.card.data_dir, self.card.sequence, self.card.n_frames, self.card.workspace / "frame_stats_cache.json")
        self.ttracks = {}
        for f in sorted(fs):
            for i in fs[f]:
                self.ttracks.setdefault(int(i), []).append(int(f))
        self._trk = {}
        self.next_id = self.state.next_id          # never goes down: an id of the tracking is never given out again
        self.history = []                          # history[v - 1]: the tracks merge v touched (ids after it)
        self.bad_ids = 0                           # merges refused because an episode's ids did not fit the frames
        self.pool = ThreadPoolExecutor(16)         # merges read and write their frames in parallel
        if self.mirror:
            shutil.rmtree(scratch, ignore_errors=True)          # what a stopped run left
            self.mirror.mkdir(parents=True)
            list(self.pool.map(lambda p: shutil.copyfile(p, self.mirror / p.name), list(self.state.live.glob("man_seg*.tif"))))
        self.scoring = bool(getattr(self.card, "reference", None))
        if self.scoring:
            self.found0 = S.base_findings(self.card, CACHE)
            self.res0 = S.classify(self.card, self.found0)
            self.found = list(self.found0)
            self.res, self.items = self.res0, S.items(self.found0, self.res0)
            self.score(self.state.live_frames(), [])       # a resumed run: the frames earlier episodes changed

    def tracker(self, f):
        if f not in self._trk:
            if len(self._trk) > 64:
                self._trk.pop(next(iter(self._trk)))
            self._trk[f] = self.state.tracker(f)
        return self._trk[f]

    def now(self, tid, f):
        """The current track on the tracker's mask of track tid in frame f, or None (deleted or mostly redrawn)."""
        m = self.tracker(f) == tid
        if not m.any():
            return None
        cur = self.state.labels(f)[m]
        ids, n = np.unique(cur[cur > 0], return_counts=True)
        if not len(ids):
            return None
        k = int(n.argmax())
        return int(ids[k]) if 2 * n[k] > m.sum() else None

    def now_near(self, tid, t):
        """The current track of tracker track tid at its frame nearest to t."""
        fr = self.ttracks.get(int(tid))
        if not fr:
            return None
        return self.now(tid, min(fr, key=lambda f: abs(f - t)))

    def alarm(self, al):
        """-> (the alarm in current ids, or None when it no longer stands)."""
        ev = al.get("evidence") or {}
        cur = self.now(al["id"], al["t"])
        if cur is None:
            return None
        fr = self.state.tracks()[cur]
        if ("start" in ev and fr[0] != al["t"]) or ("end" in ev and fr[-1] != al["t"]):
            return None
        new = dict(al, id=cur, tracker_id=al["id"])
        new["evidence"] = dict(ev, track=cur)
        if ev.get(PARTNER) is not None and self.state.parent0.get(al["id"]) == ev[PARTNER]:
            new["evidence"].pop(PARTNER)       # the tracker's mother of this track, not a guess of the screen: the episode
        elif ev.get(PARTNER) is not None:      # reads who the mother is now from the tracking itself
            p = self.now_near(ev[PARTNER], al["t"])
            if p is None or p == cur:
                new["evidence"].pop(PARTNER)
            else:
                new["evidence"][PARTNER] = p
        return new

    def score(self, frames, targets):
        """The episode's edits (already baked into the live frames) on the whole field; updates the current findings."""
        found = list(self.found)
        ref = str(self.card.gt(self.card.reference) / "SEG")
        for x in pmap(T._findings_of_files, [(f, str(self.state.live), ref) for f in frames], 16):
            found[x[0]] = x
        res = S.classify(self.card, found, self.state.parent)
        ia = S.items(found, res)
        fixed = S._artifact_events(S.events({k: v for k, v in self.items.items() if k not in ia}))
        intro = S._artifact_events(S.events({k: v for k, v in ia.items() if k not in self.items}))
        sc = {"total_before": total(self.res, self.card), "total_after": total(res, self.card),
              "fixed": [list(e) for e in fixed], "introduced": [list(e) for e in intro],
              "targets": [dict(zip(("left", "of"), S.target_left(t, ia, self.found0))) for t in targets]}
        self.found, self.res, self.items = found, res, ia
        return sc

    def snapshot(self, d):
        """The current tracking for one episode: live/ hard-linked into d, and copies of the frame stats and the
        division table -> (d, fs, parent, version)."""
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        # in the pool: one link is ~20 ms on the NFS share, 441 of them one after another held the scheduler ~10 s
        # (with --scratch the links are on the local disk: d is there, and so is the copy of live/ they point to)
        list(self.pool.map(lambda p: os.link(p, d / p.name), list((self.mirror or self.state.live).glob("man_seg*.tif"))))
        fs = {f: {i: list(v) for i, v in self.state.fs[f].items()} for f in range(self.state.n)}
        return d, fs, dict(self.state.parent), len(self.history)

    def _current(self, f):
        """Frame f of the shared tracking, read from disk (safe in a thread: the State's caches are not touched)."""
        p = self.state.live / f"man_seg{f:03d}.tif"
        return tifffile.imread(p).astype(np.int32) if p.exists() else self.state.tracker(f)

    def merge(self, ch, version):
        """Merge an episode's changes (changes(): computed against its snapshot, taken at `version`) into the current
        tracking -> (frames written, {episode's new id: id given}, None), or (None, None, why) when another merge
        since the snapshot changed the same pixels or touched the same tracks."""
        s = self.state
        new0 = ch["new0"]
        others = set().union(*self.history[version:]) if len(self.history) > version else set()
        common = {i for i in ch["touched"] if i < new0} & others
        if common:
            return None, None, f"tracks {sorted(common)[:8]} touched by another episode"
        self.next_id = max(self.next_id, s.next_id, max((i for d in s.fs.values() for i in d), default=0) + 1)
        # the episode's new ids keep their offsets (with one worker: exactly the ids State.bake() kept)
        remap = {i: self.next_id + i - new0 for i in sorted(i for i in ch["touched"] if i >= new0)}
        if remap and max(remap.values()) >= 2**16:
            # Seen once (j1_H6, 2026-12-13, after 2860 merges with the next id near 3070): one episode came back with an
            # id far above the ids it gave out, and the assertion in write() ended a movie three hours in. The episode
            # is refused and its event runs again. When the tracking itself is out of ids, or it keeps happening, the
            # run still ends here.
            self.bad_ids += 1
            why = (f"the episode's ids do not fit the uint16 frames: its ids {sorted(remap)[:4]}..{max(remap)} from its first new "
                   f"id {new0} ({ch['n_new']} given out) would become {min(remap.values())}..{max(remap.values())} (next id {self.next_id})")
            assert self.next_id < 2**16 - 4096 and self.bad_ids <= 5, "track ids beyond uint16: " + why
            return None, None, why
        lut = None
        if remap:
            lut = np.arange(max(remap) + 1, dtype=np.int64)
            for i, j in remap.items():
                lut[i] = j

        def build(f):
            idx, was, now = ch["frames"][f]
            cur = self._current(f)
            flat = cur.reshape(-1)
            if others and (flat[idx] != was).any():
                return f, None
            flat[idx] = lut[now] if lut is not None else now      # every id here is <= max(remap) when remap is not empty
            return f, cur

        built = dict(self.pool.map(build, sorted(ch["frames"])))
        bad = sorted(f for f, c in built.items() if c is None)
        if bad:
            return None, None, f"frame {bad[0]}: pixels changed by another episode"

        def write(f):
            cur = built[f]
            assert cur.max() < 2**16, "track ids beyond uint16"
            tmp = s.live / f".man_seg{f:03d}.tif"
            tifffile.imwrite(tmp, cur.astype(np.uint16), compression="zlib")
            if self.mirror:                 # replaced, never written in place: a snapshot's link keeps the frame it was taken with
                shutil.copyfile(tmp, self.mirror / tmp.name)
                (self.mirror / tmp.name).replace(self.mirror / f"man_seg{f:03d}.tif")
            tmp.replace(s.live / f"man_seg{f:03d}.tif")
            return f, {i: [float(p[0]), float(p[1]), a] for i, (p, a) in stats(cur).items()}

        for f, d in self.pool.map(write, sorted(built)):
            s._base.pop(f, None)
            s.fs[f] = d
        self.next_id += ch["n_new"]
        ren = lambda i: remap.get(i, i)
        if ch["parents"]:
            for d, (_, m) in ch["parents"].items():
                if m is None:
                    s.parent.pop(ren(d), None)
                else:
                    s.parent[ren(d)] = ren(m)
            tmp = s.live / ".parents.json"
            tmp.write_text(json.dumps({str(d): m for d, m in sorted(s.parent.items())}))
            tmp.replace(s.live / "parents.json")
        s._tracks = None
        s.next_id = self.next_id
        self.history.append({ren(i) for i in ch["touched"]})
        return sorted(built), remap, None


def changes(E, parent_start):
    """What an episode changed against its snapshot (in its worker thread, so that the main thread only checks and
    writes): per frame the flat indices of the changed pixels with their values before and after, the tracks touched
    (pixels or divisions), the division-table changes {daughter: (mother before, after)}, its first new id and how
    many ids it gave out."""
    frames, touched = {}, set()
    for f in E.changed_frames():
        snap, res = E.base(f), E.labels(f)
        idx = np.flatnonzero(res != snap)
        if not len(idx):
            continue
        was, now = snap.reshape(-1)[idx], res.reshape(-1)[idx]
        frames[f] = (idx, was, now)
        touched |= set(np.unique(was).tolist()) | set(np.unique(now).tolist())
    parents = {d: (parent_start.get(d), E.parent.get(d)) for d in set(parent_start) | set(E.parent)
               if parent_start.get(d) != E.parent.get(d)}
    for d, (m0, m1) in parents.items():
        touched |= {d} | {m for m in (m0, m1) if m is not None}
    touched.discard(0)
    return {"frames": frames, "touched": touched, "parents": parents, "new0": E.first_new, "n_new": E.next_id - E.first_new}


def counts(res, card):
    return {k: sum(1 for e in res["seg"] if e[0] == k) for k in T.SEG_KINDS} | \
           {k: sum(1 for e in res["link"] if e[0] == k) for k in S.link_kinds(card)}


def total(res, card):
    return sum(counts(res, card).values())


def akey(al):
    ev = al.get("evidence") or {}
    return f"{al['id']}@{al['t']}:{'start' if 'start' in ev else 'end' if 'end' in ev else '?'}"


def ordered(events, how):
    if how == "score":
        return sorted(events, key=lambda c: (-max((al.get("score") or 0) for al in c["alarms"]), c["t"], c["id"]))
    return sorted(events, key=lambda c: (c["t"], c["id"]))


def overlap(e1, e2, pxy, pt):
    """Whether two events' windows (crop +- pxy px, frames +- pt) overlap, or they flag a common track."""
    ay0, ax0, ay1, ax1 = e1["crop"]
    by0, bx0, by1, bx1 = e2["crop"]
    return (e1["frames"][0] - pt <= e2["frames"][1] and e2["frames"][0] - pt <= e1["frames"][1]
            and ay0 - pxy <= by1 and by0 - pxy <= ay1 and ax0 - pxy <= bx1 and bx0 - pxy <= ax1) \
        or bool(set(e1["focus"]) & set(e2["focus"]))


class Replicas:
    """The clients of --endpoint: one, or several local replicas without a port in front (comma-separated base URLs).
    An episode keeps one replica for all its turns, so each turn finds the earlier ones in that replica's prefix
    cache; it takes the replica with the fewest episodes of this process, ties at random (2026-12-12)."""

    def __init__(self, a):
        self.clients = []
        urls = a.endpoint.split(",")
        for u in urls:
            a.endpoint = u
            c, self.extra = client_of(a)
            self.clients.append(c)
        a.endpoint = ",".join(urls)
        self.busy = [0] * len(urls)
        self.lock = threading.Lock()

    def take(self):
        with self.lock:
            i = min(range(len(self.busy)), key=lambda j: (self.busy[j], random.random()))
            self.busy[i] += 1
        return i

    def give(self, i):
        with self.lock:
            self.busy[i] -= 1


def episode(job, a, client, extra, card):
    """One episode on its snapshot (in a worker thread) -> (trajectory, its changes against the snapshot)."""
    E = State(card, live_dir=job["snap"], fs=job["fs"], parent=job["parent"])
    parent_start = dict(E.parent)
    env = Env(job["case"], E, job["dir"], mode=a.mode, max_calls=6 if a.mode == "fixed" else a.max_calls, version=a.harness)
    env.inline = a.inline
    env.no_prefetch = a.no_prefetch
    i = client.take()
    try:
        traj = loop.run(client.clients[i], a.model, env, extra_body=extra, max_tokens=a.max_tokens, temperature=a.temperature,
                        log=log if a.verbose else None, max_turns=a.max_turns, keep_reasoning=a.keep_reasoning,
                        think_retry=a.think_retry)
    finally:
        client.give(i)
    traj["case"] = job["case"]
    traj["tool_log"] = list(env.log)
    if traj["status"] == "api_error" and "Error code: 400" in traj.get("error", ""):
        # the request itself is refused (e.g. more pictures than the server takes in one prompt): run again it would
        # be refused again, so the episode ends here as one that hit max_turns does, its committed edits kept
        traj["status"] = "bad_request"
    return traj, (changes(E, parent_start) if traj["status"] != "api_error" else None)


def run(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    ledger = out / "ledger.jsonl"
    done = [json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    seen = {r["id"] for r in done}
    examined = {k for r in done if r["status"] == "ran" and r["episode_status"] == "finished" for k in r["alarms_standing"]}
    spent = sum(r.get("cost", 0) for r in done)
    if (out / "snap").exists():
        shutil.rmtree(out / "snap")       # snapshots of episodes a stopped run left unfinished
    W = Well(a.well, out, a.scratch)
    snaps = (a.scratch or out) / "snap"
    events = ordered(events_with_targets(a.well, a.events), a.order)
    if a.only:
        events = [e for e in events if any(x in e["id"] for x in a.only)]
    if a.limit:
        events = events[: a.limit]
    nev = len(events)
    log(f"{a.well}: {nev} events, {len(seen)} done before (${spent:.2f}); {len(W.state.live_frames())} frames changed so far"
        + (f"; errors {total(W.res0, W.card)} (tracker) -> {total(W.res, W.card)}" if W.scoring else "")
        + f"; {a.workers} worker(s)")
    client = Replicas(a)
    extra = client.extra
    pending = [(k, ev) for k, ev in enumerate(events) if ev["id"] not in seen]
    conflicts = Counter()               # event id -> attempts refused at merge
    running = {}                        # future -> job
    stop = None                         # why no more episodes start
    t_run = time.time()

    def skip_or_job(k, ev, busy=()):
        """The event's skip record (written here), "blocked" when its flagged tracks are now a running episode's, or
        the job of its episode on a snapshot of now."""
        rec = {"id": ev["id"], "n": k, "t": ev["t"], "kind": ev["kind"], "focus_tracker": ev["focus"],
               "alarms_tracker": [akey(al) for al in ev["alarms"]]}
        standing = [s for s in (W.alarm(al) for al in ev["alarms"]) if s]
        fresh = [s for s in standing if akey(dict(s, id=s["tracker_id"])) not in examined]
        if not a.no_skip and (not standing or not fresh):
            rec["status"] = "resolved" if not standing else "examined"
            if W.scoring and not a.no_episode_score:
                rec["targets"] = [dict(zip(("left", "of"), S.target_left(t, W.items, W.found0))) for t in ev["targets"]]
            write(ledger, rec)
            log(f"[{k + 1}/{nev}] {ev['id']} [{ev['kind']}] {rec['status']}"
                + (f", target left {rec['targets']}" if ev["targets"] and "targets" in rec else ""))
            return None
        # the flagged tracks under their current ids: those of the standing alarms (with --no-skip and none standing,
        # whatever now covers the flagged tracks)
        focus = list(dict.fromkeys(al["id"] for al in standing)) or \
            list(dict.fromkeys(x for x in (W.now_near(i, ev["t"]) for i in ev["focus"]) if x is not None))
        if not focus:
            rec["status"] = "gone"
            write(ledger, rec)
            log(f"[{k + 1}/{nev}] {ev['id']} [{ev['kind']}] gone (no flagged track left)")
            return None
        if any(set(focus) & j["focus"] for j in busy):
            return "blocked"
        case = dict(ev, focus=focus, alarms=standing, focus_tracker=ev["focus"])
        d = out / "episodes" / ev["id"]
        if d.exists():                  # an attempt that was not merged (conflict) or that a stopped run left
            n = conflicts[ev["id"]]
            old = d.with_name(f"{ev['id']}.conflict{n}") if n else None
            if old and not old.exists():
                d.rename(old)
            else:
                shutil.rmtree(d)
        snap, fs, parent, version = W.snapshot(snaps / ev["id"])
        return {"k": k, "ev": ev, "rec": rec, "case": case, "standing": standing, "focus": set(focus), "dir": d,
                "snap": snap, "fs": fs, "parent": parent, "version": version, "t0": time.time()}

    def start_some(pool):
        nonlocal stop
        blocked = set()                 # ids found blocked in this call
        while not stop and pending and len(running) < a.workers:
            if a.max_cost and spent >= a.max_cost:
                stop = f"${spent:.2f} spent (--max-cost {a.max_cost})"
                return
            busy = [j for j in running.values()]
            pick = None
            for n, (k, ev) in enumerate(pending):
                if ev["id"] in blocked:
                    continue
                alone = conflicts[ev["id"]] >= a.max_conflicts
                if alone and busy:      # refused too often: it runs when nothing else does, and nothing starts before it
                    return
                if any(overlap(ev, j["ev"], a.pad_xy, a.pad_t) for j in busy):
                    continue
                pick = n
                break
            if pick is None:
                return
            k, ev = pending.pop(pick)
            job = skip_or_job(k, ev, busy)
            if job is None:
                continue
            if job == "blocked":        # its flagged tracks are now another running one's: not before one of those ends
                pending.insert(pick, (k, ev))   # (2026-11-27: retried at once, it span here for 70 min on 01_A2c)
                blocked.add(ev["id"])
                continue
            running[pool.submit(episode, job, a, client, extra, W.card)] = job

    def finish_one(job, result):
        nonlocal spent, stop
        k, ev, rec, d = job["k"], job["ev"], job["rec"], job["dir"]
        traj, ch = result
        d.mkdir(parents=True, exist_ok=True)
        if traj["status"] == "api_error":
            (d / "trajectory.json").write_text(json.dumps(traj, indent=1, default=str))
            stop = stop or f"the endpoint cut {ev['id']} short ({traj.get('error', '')[:300]})"
            log(f"[{k + 1}/{nev}] {ev['id']} api_error: not merged, runs again when the run is started again")
            return
        spent += traj["cost"]
        frames, remap, why = W.merge(ch, job["version"])
        shutil.rmtree(job["snap"], ignore_errors=True)
        if why:
            conflicts[ev["id"]] += 1
            traj["conflict"] = why
            (d / "trajectory.json").write_text(json.dumps(traj, indent=1, default=str))
            log(f"[{k + 1}/{nev}] {ev['id']} not merged ({why}); runs again from the current tracking "
                f"(attempt {conflicts[ev['id']] + 1})")
            pending.insert(next((n for n, (kk, _) in enumerate(pending) if kk > k), len(pending)), (k, ev))
            return
        if W.scoring and not a.no_episode_score:
            traj["score"] = W.score(frames, ev["targets"])
        traj["merge"] = {"snapshot": job["version"], "merged_as": len(W.history), "new_ids": remap,
                         "attempt": conflicts[ev["id"]] + 1}
        (d / "trajectory.json").write_text(json.dumps(traj, indent=1, default=str))
        if traj["status"] == "finished":
            examined.update(akey(dict(s, id=s["tracker_id"])) for s in job["standing"])
        sc = traj.get("score") or {}
        rec.update(status="ran", decision=(traj["finish"] or {}).get("decision"), episode_status=traj["status"],
                   focus=sorted(job["focus"]), alarms_standing=[akey(dict(s, id=s["tracker_id"])) for s in job["standing"]],
                   calls=traj["calls"], frames_changed=len(frames), edits=traj["edits"], cost=round(traj["cost"], 4),
                   seconds=traj["seconds"], snapshot=job["version"], merged_as=len(W.history),
                   attempt=conflicts[ev["id"]] + 1, new_ids={str(i): j for i, j in remap.items()})
        if sc:
            rec.update(errors=[sc["total_before"], sc["total_after"]], fixed=len(sc["fixed"]), introduced=len(sc["introduced"]),
                       targets=sc["targets"])
        write(ledger, rec)
        log(f"[{k + 1}/{nev}] {ev['id']} [{ev['kind']}] {traj['status']} {rec['decision']} calls {traj['calls']} "
            f"frames {len(frames)}" + (f" errors {sc['total_before']} -> {sc['total_after']} (+{len(sc['fixed'])} fixed, "
                                       f"{len(sc['introduced'])} new) target left {sc['targets']}" if sc else "")
            + f" {traj['seconds']:.0f} s ${traj['cost']:.3f} (total ${spent:.2f}; {len(pending)} waiting, {len(running)} running)")

    crash = None
    with ThreadPoolExecutor(a.workers) as pool:
        start_some(pool)
        while running:
            fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in sorted(fin, key=lambda f: running[f]["k"]):
                job = running.pop(fut)
                try:
                    result = fut.result()
                except Exception as ex:     # a bug in the harness: let the others end, keep what they did, then raise
                    crash = crash or ex
                    stop = stop or f"{job['ev']['id']} raised {type(ex).__name__}: {ex}"
                    log(f"[{job['k'] + 1}/{nev}] {job['ev']['id']} raised {type(ex).__name__}: {ex}")
                    continue
                finish_one(job, result)
            start_some(pool)
    shutil.rmtree(a.scratch or out / "snap", ignore_errors=True)
    log(f"{len(W.history)} merges, {sum(conflicts.values())} refused, {time.time() - t_run:.0f} s")
    if crash:
        raise crash
    if stop:
        log(f"stopped: {stop}; start again to resume")
        sys.exit(2)
    finish(a, None if a.no_episode_score else W)      # without episode scores W's findings are the tracker's: score anew


def write(ledger, rec):
    with open(ledger, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def finish(a, W=None):
    """The whole tracking in CTC layout and summary.json."""
    W = W or Well(a.well, a.out)
    s = W.state
    (a.out / "SEG").mkdir(exist_ok=True); (a.out / "TRA").mkdir(exist_ok=True)
    span = {}
    for f in range(s.n):
        lab = s.base(f)
        tifffile.imwrite(a.out / "SEG" / f"man_seg{f:03d}.tif", lab.astype(np.uint16), compression="zlib")
        for i in s.fs[f]:
            b, e = span.get(i, (f, f))
            span[i] = (min(b, f), max(e, f))
    par = {d: m for d, m in s.parent.items() if d in span and m in span}       # {} on a card whose cells do not divide
    (a.out / "TRA" / "man_track.txt").write_text("".join(f"{i} {b} {e} {par.get(i, 0)}\n" for i, (b, e) in sorted(span.items())))
    ledger = a.out / "ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    ran = [r for r in rows if r["status"] == "ran"]
    summary = {"well": a.well, "events": len(rows), "status": dict(Counter(r["status"] for r in rows)),
               "decisions": dict(Counter(r.get("decision") for r in ran)), "cost": round(sum(r.get("cost", 0) for r in ran), 2),
               "seconds": round(sum(r.get("seconds", 0) for r in ran)), "frames_changed": len(s.live_frames())}
    if s.divides:
        summary["divisions"] = {"tracker": len(set(s.parent0.values())), "composed": len(set(par.values()))}
    if W.scoring:
        summary["errors"] = {"tracker": counts(W.res0, W.card) | {"total": total(W.res0, W.card)},
                             "composed": counts(W.res, W.card) | {"total": total(W.res, W.card)}}
        # the events' target errors in the final tracking, by the event's kind (an event's own record has them as they
        # were right after it)
        evs = {e["id"]: e for e in events_with_targets(a.well, a.events)}
        gone = Counter()
        for r in rows:
            for t in evs[r["id"]]["targets"]:
                left, _ = S.target_left(t, W.items, W.found0)
                gone[(r["kind"], left == 0)] += 1
        kinds = sorted({k for k, _ in gone})
        summary["targets_gone_at_end"] = {k: f"{gone[(k, True)]} of {gone[(k, True)] + gone[(k, False)]}" for k in kinds} | \
            {"all": f"{sum(v for (k, g), v in gone.items() if g)} of {sum(gone.values())}"}
        summary["fixed_introduced_by_episodes"] = [sum(r.get("fixed", 0) for r in ran), sum(r.get("introduced", 0) for r in ran)]
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--well", required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--events", default="alarm10w25", help="the screen's event set: work/runs/<well>_events_<events>")
    p.add_argument("--order", choices=["time", "score"], default="time")
    p.add_argument("--no-skip", action="store_true", help="run every event, also when its alarms are gone or were examined")
    p.add_argument("--workers", type=int, default=1, help="episodes at once (1: the serial run)")
    p.add_argument("--scratch", type=Path, help="a folder of this run's own on a local disk for the episodes' snapshots "
                   "(removed at the start and at the end); without it they are hard links inside --out")
    p.add_argument("--pad-xy", type=int, default=32, help="px added to an event's crop when checking overlap with running ones")
    p.add_argument("--pad-t", type=int, default=3, help="frames added to an event's frames when checking overlap")
    p.add_argument("--max-conflicts", type=int, default=4, help="refused merges after which an event runs alone (it waits for every running episode to end)")
    p.add_argument("--episode-score", dest="no_episode_score", action="store_false",
                   help="also score each episode as it is merged (~1.5 s each in the main thread; its forked pool can deadlock "
                   "with --workers > 1); by default only the final tracking is scored (finish)")
    p.set_defaults(no_episode_score=True)
    p.add_argument("--model", required=True); p.add_argument("--endpoint", default="openrouter", help="openrouter, or the base URL of a local server")
    p.add_argument("--mode", choices=["agent", "fixed", "hybrid", "near"], default="agent")
    p.add_argument("--harness", type=int, default=2); p.add_argument("--max-calls", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=16000); p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--temperature", type=float); p.add_argument("--effort"); p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--keep-reasoning", action="store_true", help="send each turn's reasoning back with the history (agentic_probe.py)")
    p.add_argument("--think-retry", type=int, default=0, help="a turn the token limit cut before a call is asked again with "
                   "thinking off and this many tokens (agentic_probe.py, harness.agentic.loop.turns); 0: off")
    p.add_argument("--service-tier", default=""); p.add_argument("--provider", default="")
    p.add_argument("--inline", action="store_true", help="pictures inside the tool results (the student's format)")
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--max-cost", type=float, default=0, help="stop starting episodes once this many $ are spent")
    p.add_argument("--limit", type=int, default=0, help="only the first n events of the order")
    p.add_argument("--only", nargs="*", help="only the events whose id contains one of these")
    p.add_argument("--verbose", action="store_true", help="log every tool call")
    p = sub.add_parser("finish")
    p.add_argument("--well", required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--events", default="alarm10w25")
    a = ap.parse_args()
    {"run": run, "finish": finish}[a.cmd](a)
