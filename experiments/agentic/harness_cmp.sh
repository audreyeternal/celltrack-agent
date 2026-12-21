#!/bin/bash
# Harness comparison: run the same model and cases in a general coding harness (Codex CLI)
# via scripts/run/agentic_codex.py in `skill` and `raw` arms. SAM2 must be running (HARNESS_SAM_URL).
#
# Usage:
#   WS=/path/to/scratch bash experiments/agentic/harness_cmp.sh <name> <provider> <model> <skill_cap_usd> <raw_cap_usd> [workers]
#   -> work/agentic/v6/harness_cmp/<name>_{skill,raw}
set -u
cd "$(dirname "$0")/../.." || exit 1
. scripts/run/sam_env.sh

PY="${PYTHON_BIN:-python} -W ignore"
N="${1:?run_name}"
PR="${2:?provider}"
M="${3:?model}"
C1="${4:?skill_cap}"
C2="${5:?raw_cap}"
W="${6:-4}"
V="work/agentic/v6/harness_cmp"
L="output/logs/agentic/ablation"
mkdir -p "$L"
WS="${WS:?set WS to a temporary workspace directory outside the repository}"

for arm in ${ARMS:-skill raw}; do
  cap=$([ "$arm" = skill ] && echo "$C1" || echo "$C2")
  $PY scripts/run/agentic_codex.py run --arm "$arm" --cases "${CASES:-$V/cases.json}" --out "$V/${N}_$arm" \
    --model "$M" --provider "$PR" --workers "$W" --max-cost "$cap" --ws "$WS" --timeout "${TIMEOUT:-1200}" \
    >> "$L/cmp_${N}_$arm.log" 2>&1
  echo "$(date +%m-%d\ %H:%M:%S) $N $arm: $(tail -n 1 "$L/cmp_${N}_$arm.log")" >> "$L/chain.log"
done
