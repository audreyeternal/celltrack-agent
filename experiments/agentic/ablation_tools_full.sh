#!/bin/bash
# Full-benchmark (647 cases, 881 targets across all 7 collections) leave-one-out tool ablation.
#
# Usage:
#   bash experiments/agentic/ablation_tools_full.sh [variants...]
#   -> work/agentic/v6/ablation_full/<run_name>_<variant>
#
# Environment overrides:
#   PYTHON_BIN (python), MODEL_DIR (models/qwen38-dpo), RUN_NAME (agent_dpo),
#   GPUS (0), TP (1), GPU_UTIL (0.8), PORT (8069), WORKERS (8), HARNESS_SAM_URL
set -u
cd "$(dirname "$0")/../.." || exit 1
. scripts/run/sam_env.sh

PY="${PYTHON_BIN:-python} -W ignore"
M="${MODEL_DIR:-models/qwen38-dpo}"
N="${RUN_NAME:-agent_dpo}"
GPUS="${GPUS:-0}"
TP="${TP:-1}"
PORT="${PORT:-8069}"
WORKERS="${WORKERS:-8}"
VARS=("$@")
[ ${#VARS[@]} -gt 0 ] || VARS=(none no_run_sam no_inspect_lineage no_inspect_motion no_inspect_frames no_zoom_in)

V="work/agentic/v6/ablation_full"
L="output/logs/agentic/ablation_full"
mkdir -p "$V" "$L"
say() { echo "$(date +%m-%d\ %H:%M:%S) $*" | tee -a "$L/chain.log"; }

# 1. Build unified 647-case file across all 7 benchmark collections
$PY - <<'PY'
import json
from pathlib import Path
ROOT = Path(".")
parts = [
    ("ce", ROOT / "work/agentic/eval2/cases.json"),
    ("id", ROOT / "work/agentic/v6/test/cases.json"),
    ("ood_bsub", ROOT / "work/agentic/v6/ood_bsub/cases.json"),
    ("ood_epicure", ROOT / "work/agentic/v6/ood_epicure/cases.json"),
]
out = []
seen = set()
for tag, fp in parts:
    for c in json.loads(fp.read_text()):
        if tag == "id" and c.get("collection") == "btrack":
            continue
        assert c["id"] not in seen, f"Duplicate case id: {c['id']}"
        seen.add(c["id"])
        out.append(c)
assert len(out) == 647, f"Expected 647 cases, got {len(out)}"
Path("work/agentic/v6/ablation_full/cases.json").write_text(json.dumps(out, indent=1))
print(f"Wrote {len(out)} unique cases (targets={sum(len(c['targets']) for c in out)})")
PY
[ $? -eq 0 ] || exit 1

# 2. Serve model
say "serving $M on GPUs $GPUS port $PORT"
TP="$TP" GPU_UTIL="${GPU_UTIL:-0.8}" MAX_SEQS="${MAX_SEQS:-12}" \
  setsid nohup scripts/train/serve_qwen38.sh "$M" "$GPUS" "$PORT" > "$L/serve_${N}.log" 2>&1 &
SP=$!
stop() {
  kill -TERM -- -$SP 2>/dev/null || true
  sleep 10
  kill -KILL -- -$SP 2>/dev/null || true
}
trap stop EXIT

until curl -s "127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; do
  sleep 10
  kill -0 $SP 2>/dev/null || { say "server died, FAILED"; exit 1; }
done

# 3. Run all leave-one-out variants on all 647 cases
for v in "${VARS[@]}"; do
  case $v in
    full) X=() ;;
    none) X=(--drop-tools zoom_in,inspect_frames,inspect_motion,inspect_lineage,run_sam) ;;
    no_prefetch) X=(--no-prefetch) ;;
    no_report) X=(--no-report) ;;
    no_*) X=(--drop-tools "${v#no_}") ;;
    *) say "unknown variant $v"; continue ;;
  esac
  say "starting $v (647 cases, $WORKERS workers)"
  $PY scripts/run/agentic_probe.py run \
    --cases "$V/cases.json" \
    --out "$V/${N}_$v" \
    --model "${SERVED_MODEL_NAME:-qwen3.8-27b}" \
    --endpoint "http://127.0.0.1:$PORT/v1" \
    --mode agent --harness 2 --max-calls 16 --workers "$WORKERS" \
    --effort low --keep-reasoning --temperature 0 --max-tokens 32000 --inline --max-turns 30 "${X[@]}" \
    > "$L/${N}_$v.log" 2>&1
  say "done $v rc=$? $(tail -n 1 "$L/${N}_$v.log" | cut -c1-120)"
done
say "ALL FULL-BENCHMARK ABLATIONS DONE"
