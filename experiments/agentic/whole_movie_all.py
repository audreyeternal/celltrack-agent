"""Run whole-movie agentic proofreading (Round 1 + Round 2) across all held-out test collections
(ComplexEye, EpiCure, DeepSea, CTC 02, DNN, B. subtilis, TOIAM; 110 movies total).

Uses longest-job-first scheduling across movies with a shared global worker budget, full resumability via
summary.json + ledger.jsonl, and training-free Round 2 (endpoints.py + round2.py new/keep).

Usage:
  python experiments/agentic/whole_movie_all.py [--collections ComplexEye EpiCure DeepSea CTC02 DNN Bsub TOIAM]
      [--name agent_dpo] [--model qwen3.8-27b] [--endpoint http://127.0.0.1:8069/v1]
      [--max-total-workers 48] [--movies 16] [--quota-scale 1.0] [--think-retry 0] [--skip-r2]

Outputs are written to work/agentic/compose/<movie>_<name>[_r2pair], with logs under
output/logs/agentic/whole_movie_<name>/. Multiple comma-separated model endpoints can be passed via --endpoint.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness import config as cfg
from harness.agentic import score as S
from harness.eval import taxonomy as T

PY = os.environ.get("PYTHON_BIN", sys.executable)
SAM_URLS = os.environ.get("HARNESS_SAM_URL", "http://127.0.0.1:8771")
POLICY = "work/allsets_v1/policy.yaml"
LOG_DIR = ROOT / "output/logs/agentic/whole_movie"
OUT_ROOT = ROOT / "work/agentic/compose"
NAME = "agent_dpo"           # --name
THINK_RETRY = 0              # --think-retry
QUOTA_SCALE = 1.0            # --quota-scale
CE_TRAIN = "08_C4z 04_G8z 02_F2z 08_D7c 17_C8c 03_F2c 08_A7c 08_H4c 09_A1c 02_F8c".split()


def ts():
    return time.strftime("%H:%M:%S")


def gather_movies(selected_cols):
    split_rows = list(csv.DictReader(open(ROOT / "experiments/agentic/collection_config/split.tsv"), delimiter="\t"))
    all_cols = {
        "ComplexEye": [(w, "alarm10w25") for w in ("01_A1c", "01_A2c", "01_A3c")],
        "EpiCure": [(w, f"work/ood_epicure/runs/{w}_events") for w in sorted(p.stem for p in (ROOT / "cards/ood_epicure").glob("*.yaml"))],
        "DeepSea": [(r["tracking"], f"work/allsets_v1/runs/{r['tracking']}_events") for r in split_rows if r["collection"] == "deepsea" and r["role"].startswith("test")],
        "CTC02": [(w, f"work/runs/{w}_events_endpoints") for w in sorted(p.stem for p in (ROOT / "cards/ctc").glob("*02c.yaml"))],
        "DNN": [(r["tracking"], f"work/allsets_v1/runs/{r['tracking']}_events") for r in split_rows if r["collection"] == "dnn" and r["role"].startswith("test")],
        "Bsub": [(w, f"work/ood_bsub/runs/{w}_events") for w in sorted(p.stem for p in (ROOT / "cards/ood_bsub").glob("*.yaml"))],
        "TOIAM": [(w, f"work/agentic/runs/{w}_events") for w in ["03tf", "04tf"]],
    }
    jobs = []
    for col in selected_cols:
        for well, ev_rel in all_cols[col]:
            ev_path = ROOT / (f"work/runs/{well}_events_{ev_rel}" if col == "ComplexEye" else ev_rel) / "events.json"
            n_ev = len(json.loads(ev_path.read_text())) if ev_path.exists() else 0
            jobs.append({"col": col, "well": well, "ev_rel": ev_rel, "n_ev": n_ev})
    # Longest-job-first so big CTC movies start immediately and don't create a straggler tail
    jobs.sort(key=lambda x: (-x["n_ev"], x["col"], x["well"]))
    return jobs


def link_passthrough(src_gt: Path, dst: Path, well: str, note: str):
    """When a round has 0 events, symlink SEG and TRA from src_gt and write a minimal summary.json."""
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("SEG", "TRA"):
        target = dst / sub
        if target.exists() or target.is_symlink():
            if target.is_symlink():
                target.unlink()
            else:
                shutil.rmtree(target)
        target.symlink_to((src_gt / sub).resolve())
    (dst / "summary.json").write_text(json.dumps({
        "well": well,
        "events": 0,
        "status": {"passthrough": 1},
        "note": note,
        "seconds": 0,
    }, indent=1))


def env_with_sam():
    e = os.environ.copy()
    e["HARNESS_SAM_URL"] = SAM_URLS
    e["PYTHONWARNINGS"] = "ignore"
    e["OMP_NUM_THREADS"] = "4"
    e["MKL_NUM_THREADS"] = "4"
    return e


def run_cmd(cmd, log_file: Path, env=None):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a") as fh:
        fh.write(f"\n=== [{ts()}] CMD: {' '.join(map(str, cmd))} ===\n")
        fh.flush()
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return p.returncode


def run_r1(job, workers, endpoint, model):
    well, ev_rel, n_ev = job["well"], job["ev_rel"], job["n_ev"]
    out = OUT_ROOT / f"{well}_{NAME}"
    if (out / "summary.json").exists():
        return "cached", out
    if n_ev == 0:
        card = cfg.Card(cfg.find_card(well))
        link_passthrough(card.gt(), out, well, "zero events in round 1")
        return "zero", out

    log_f = LOG_DIR / f"{well}_r1.log"
    cmd = [
        PY, "-W", "ignore", "scripts/run/agentic_compose.py", "run",
        "--well", well,
        "--out", str(out),
        "--events", ev_rel,
        "--model", model,
        "--endpoint", endpoint,
        "--mode", "agent",
        "--harness", "2",
        "--max-calls", "16",
        "--temperature", "0",
        "--inline",
        "--effort", "low",
        "--keep-reasoning",
        "--max-tokens", "32000",
        "--max-turns", "30",
        "--workers", str(workers),
    ] + (["--think-retry", str(THINK_RETRY)] if THINK_RETRY else [])
    rc = run_cmd(cmd, log_f, env=env_with_sam())
    if rc != 0 or not (out / "summary.json").exists():
        return f"FAILED(rc={rc})", out
    return "ok", out


def run_r2(job, workers, endpoint, model):
    well = job["well"]
    r1_dir = OUT_ROOT / f"{well}_{NAME}"
    r2_seq = f"{well}_{NAME}_r2pair"
    r2_out = OUT_ROOT / r2_seq
    if (r2_out / "summary.json").exists():
        return "cached", 0, r2_out
    if not (r1_dir / "TRA/man_track.txt").exists():
        return "no_r1", 0, r2_out

    orig_card_path = cfg.find_card(well)
    orig_card = cfg.Card(orig_card_path)
    r1_anchors = orig_card.workspace / "anchors_endpoints.json"
    r2_card = ROOT / "work/rounds" / r2_seq / "card.yaml"
    r2_ev_base = ROOT / "work/runs" / f"{r2_seq}_events"
    r2_ev_rel = f"work/runs/{r2_seq}_events_r2pair"
    r2_ev_dir = ROOT / r2_ev_rel
    log_f = LOG_DIR / f"{well}_r2.log"
    env = env_with_sam()

    # Step 1: round2.py prep + endpoints.py + round2.py new + event_run.py select + round2.py keep
    if r2_ev_base.exists():
        shutil.rmtree(r2_ev_base)
    if (ROOT / "work/rounds" / r2_seq).exists():
        shutil.rmtree(ROOT / "work/rounds" / r2_seq)

    if job["col"] == "ComplexEye":      # the steps of compose_round2.sh: the trained endpoint screen, policy pair w25
        r1_anchors = orig_card.workspace / "anchors_endpoint10.json"
        prep_cmds = [
            [PY, "-W", "ignore", "scripts/run/round2.py", "prep",
             "--card", str(orig_card_path), "--composed", str(r1_dir), "--seq", r2_seq],
            [PY, "-W", "ignore", "scripts/screen/endpoint_detector.py", "anchors", "--card", str(r2_card),
             "--dir", "work/screen/endpoint_detector10_r2", "--pairs-dir", "work/screen/break_detector10_r2",
             "--out", "anchors_endpoint10.json", "--train", *CE_TRAIN, "--test", r2_seq],
            [PY, "-W", "ignore", "scripts/run/round2.py", "new", "--card", str(r2_card), "--round1", str(r1_anchors)],
            [PY, "-W", "ignore", "scripts/run/event_run.py", "select",
             "--card", str(r2_card), "--policy", "policies/p_pair_w25.yaml", "--out", str(r2_ev_base),
             "--rule", "pair", "--n-control", "9999", "--n-changed", "9999"],
            [PY, "-W", "ignore", "scripts/run/round2.py", "keep",
             "--card", str(r2_card), "--events-dir", str(r2_ev_base)],
        ]
    else:
        prep_cmds = [
            [PY, "-W", "ignore", "scripts/run/round2.py", "prep",
             "--card", str(orig_card_path), "--composed", str(r1_dir), "--seq", r2_seq],
            [PY, "-W", "ignore", "scripts/ctc/endpoints.py", "--card", str(r2_card)],
            [PY, "-W", "ignore", "scripts/run/round2.py", "new",
             "--card", str(r2_card), "--round1", str(r1_anchors), "--queue", "anchors_endpoints.json"],
            [PY, "-W", "ignore", "scripts/run/event_run.py", "select",
             "--card", str(r2_card), "--policy", POLICY, "--out", str(r2_ev_base),
             "--rule", "pair", "--n-control", "999999", "--n-changed", "999999"],
            [PY, "-W", "ignore", "scripts/run/round2.py", "keep",
             "--card", str(r2_card), "--events-dir", str(r2_ev_base)],
        ]
    for cmd in prep_cmds:
        rc = run_cmd(cmd, log_f, env=env)
        if rc != 0:
            return f"PREP_FAILED(rc={rc})", 0, r2_out

    kept = json.loads((r2_ev_base / "sample.json").read_text())
    n_r2 = len(kept)
    if n_r2 == 0:
        link_passthrough(r1_dir, r2_out, r2_seq, "zero new/moved endpoints in round 2; identical to round 1")
        return "zero", 0, r2_out

    r2_ev_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(r2_ev_base / "sample.json", r2_ev_dir / "events.json")

    r2_workers = max(1, min(workers, n_r2))
    cmd = [
        PY, "-W", "ignore", "scripts/run/agentic_compose.py", "run",
        "--well", r2_seq,
        "--out", str(r2_out),
        "--events", "r2pair" if job["col"] == "ComplexEye" else r2_ev_rel,
        "--model", model,
        "--endpoint", endpoint,
        "--mode", "agent",
        "--harness", "2",
        "--max-calls", "16",
        "--temperature", "0",
        "--inline",
        "--effort", "low",
        "--keep-reasoning",
        "--max-tokens", "32000",
        "--max-turns", "30",
        "--workers", str(r2_workers),
    ] + (["--think-retry", str(THINK_RETRY)] if THINK_RETRY else [])
    rc = run_cmd(cmd, log_f, env=env)
    if rc != 0 or not (r2_out / "summary.json").exists():
        return f"FAILED(rc={rc})", n_r2, r2_out
    return "ok", n_r2, r2_out


def worker_quota(n_ev: int, col: str = "") -> int:
    if col == "ComplexEye":             # as the wells' own recipe (compose_par.sh, 32 workers)
        return max(1, round(32 * QUOTA_SCALE))
    if n_ev >= 200:
        q = 12
    elif n_ev >= 60:
        q = 8
    elif n_ev >= 10:
        q = 6
    else:
        return max(1, min(round(4 * QUOTA_SCALE), n_ev))
    return max(1, min(round(q * QUOTA_SCALE), n_ev))


def err_str(d: Path):
    p = d / "summary.json"
    if not p.exists():
        return "?"
    s = json.loads(p.read_text())
    e = s.get("errors")
    if not e:
        return s.get("note", "no_err_obj")
    return f"{e['tracker']['total']}->{e['composed']['total']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collections", nargs="+", default=["ComplexEye", "EpiCure", "DeepSea", "CTC02", "DNN", "Bsub", "TOIAM"])
    ap.add_argument("--max-total-workers", type=int, default=48)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8069/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--skip-r2", action="store_true")
    ap.add_argument("--name", default="agent_dpo", help="run name: work/agentic/compose/<movie>_<name>[_r2pair]")
    ap.add_argument("--think-retry", type=int, default=0, help="agentic_compose.py --think-retry")
    ap.add_argument("--movies", type=int, default=16, help="movies at once")
    ap.add_argument("--quota-scale", type=float, default=1.0, help="multiplies a movie's episodes at once (worker_quota)")
    args = ap.parse_args()
    global NAME, THINK_RETRY, QUOTA_SCALE, LOG_DIR
    NAME, THINK_RETRY, QUOTA_SCALE = args.name, args.think_retry, args.quota_scale
    LOG_DIR = ROOT / f"output/logs/agentic/whole_movie_{NAME}"

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    jobs = gather_movies(args.collections)
    tot_ev = sum(j["n_ev"] for j in jobs)
    print(f"[{ts()}] Starting whole-movie {NAME} on {len(jobs)} movies ({tot_ev} R1 events) "
          f"across {args.collections}; max_total_workers={args.max_total_workers}", flush=True)

    # Dynamic worker-budget scheduler so we saturate 8 B300 replicas without overloading
    cond = threading.Condition()
    used_workers = 0
    done_cnt = 0
    failed = []
    t_start = time.time()

    def run_movie(job):
        nonlocal used_workers, done_cnt
        q = worker_quota(job["n_ev"], job["col"])
        # Acquire worker budget (zero-event or cached movies take 1 slot briefly)
        need = 1 if (OUT_ROOT / f"{job['well']}_{NAME}_r2pair/summary.json").exists() or job["n_ev"] == 0 else q
        with cond:
            while used_workers + need > args.max_total_workers and used_workers > 0:
                cond.wait()
            used_workers += need
        t0 = time.time()
        try:
            st1, r1_out = run_r1(job, q, args.endpoint, args.model)
            st2, n_r2, r2_out = ("skipped", 0, None)
            if not args.skip_r2 and st1 in ("ok", "cached", "zero"):
                if st1 == "zero":
                    # R1 had 0 events so R2 also has 0 events
                    r2_seq = f"{job['well']}_{NAME}_r2pair"
                    r2_out = OUT_ROOT / r2_seq
                    if not (r2_out / "summary.json").exists():
                        link_passthrough(r1_out, r2_out, r2_seq, "zero events in round 1; identical in round 2")
                    st2, n_r2 = "zero", 0
                else:
                    st2, n_r2, r2_out = run_r2(job, q, args.endpoint, args.model)
        finally:
            with cond:
                used_workers -= need
                done_cnt += 1
                cur_done = done_cnt
                if st1.startswith("FAILED") or (st2 and "FAILED" in st2):
                    failed.append((job["col"], job["well"], st1, st2))
                cond.notify_all()
        dt = time.time() - t0
        e1 = err_str(r1_out)
        e2 = err_str(r2_out) if r2_out else "-"
        print(f"[{ts()}] [{cur_done:3d}/{len(jobs)}] {job['col']:8s} {job['well']:28s} "
              f"ev={job['n_ev']:3d} | R1={st1:6s} ({e1}) | R2={st2:6s} (n={n_r2:2d}, {e2}) | {dt:5.0f}s", flush=True)

    # Launch up to 16 threads; the Condition variable enforces max_total_workers
    with ThreadPoolExecutor(max_workers=args.movies) as pool:
        futs = [pool.submit(run_movie, j) for j in jobs]
        for f in futs:
            f.result()

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n[{ts()}] ALL DONE in {elapsed:.1f} min! Completed {done_cnt}/{len(jobs)}, failures={len(failed)}", flush=True)
    if failed:
        print("FAILURES:", failed, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
