#!/bin/bash
# KIT-GE baseline on the benchmark repair cases (Loeffler et al., 2021):
# runs KIT-GE on the same initial Cellpose-SAM masks and scores the resulting tracks on every case.
#
# Usage:
#   bash experiments/agentic/kitge_baseline.sh list      # list movies and sizes
#   [JOBS=12] [SEED=0] bash experiments/agentic/kitge_baseline.sh run
#   [SEED=0] bash experiments/agentic/kitge_baseline.sh score
#   bash experiments/agentic/kitge_baseline.sh check
#
# Environment overrides:
#   PYTHON_BIN (python), KITGE_PYTHON (python), CHECK_PYTHON (python), JOBS (12), SEED (0), LIMIT (3600), FORCE
cd "$(dirname "$0")/../.." || exit 1
PY="${PYTHON_BIN:-python}"
KITGE_PY="${KITGE_PYTHON:-$PY}"
CHECK_PY="${CHECK_PYTHON:-$PY}"
SEED="${SEED:-0}"
M="kitge"
[ "$SEED" != 0 ] && M="kitge_s$SEED"
W="work/agentic/v6/baselines"
L="output/logs/agentic/baselines"
mkdir -p "$W/$M" "$L"

movies() {
  $PY -W ignore - <<'EOF'
import json, sys
sys.path.insert(0, ".")
from harness import config as cfg
wells = set()
for d in ("work/agentic/eval2", "work/agentic/v6/test", "work/agentic/v6/ood_bsub", "work/agentic/v6/ood_epicure"):
    wells |= {c["well"] for c in json.load(open(f"{d}/cases.json")) if c.get("collection") != "btrack"}
rows = []
for w in wells:
    c = cfg.Card(cfg.find_card(w))
    m = c.data_dir / f"{c.sequence}_cpsam"
    if not m.exists():
        m = c.data_dir / f"{c.sequence.replace('tf', 'f')}_cpsam"
    rows.append((w, c.images_dir, m, "true" if c.human.get("divides") else "false", c.n_frames, int(c.n_frames * c.measured["cells_per_frame"])))
for r in sorted(rows, key=lambda r: -r[5]):
    print(*r)
EOF
}

case "${1:-}" in
list) movies | column -t ;;
run)
  PIDS=()
  while read -r w f m d n size; do
    O="$W/$M/$w"
    [ -z "${FORCE:-}" ] && [ -f "$O/TRA/man_track.txt" ] && continue
    rm -rf "$O" "$W/${M}_dump/$w"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout "${LIMIT:-3600}" \
      "$KITGE_PY" -W ignore scripts/eval/kitge/link_kitge.py \
      --frames "$f" --masks "$m" --out "$O" --divides "$d" --hash-seed "$SEED" --dump "$W/${M}_dump/$w" \
      > "$L/${M}_$w.log" 2>&1 &
    PIDS+=($!)
    while :; do
      r=0
      for q in "${PIDS[@]}"; do kill -0 "$q" 2>/dev/null && r=$((r + 1)); done
      [ "$r" -lt "${JOBS:-12}" ] && break
      sleep 5
    done
  done < <(movies)
  [ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
  n=0; k=0
  while read -r w f m d n_ size; do
    k=$((k + 1))
    [ -f "$W/$M/$w/TRA/man_track.txt" ] || {
      n=$((n + 1))
      echo "$w: no tracking ($L/${M}_$w.log: $(tail -1 "$L/${M}_$w.log" 2>/dev/null | cut -c1-160))"
    }
  done < <(movies)
  echo "$(date '+%F %T') $M: $((k - n)) of $k movies tracked" ;;
score) $PY -W ignore experiments/agentic/baseline_cases.py --trk "$W/$M/{well}" --json "$W/$M.json" ;;
check) "$CHECK_PY" -W ignore scripts/eval/kitge/kitge_solver_check.py "$W/${M}_dump"/* 2>&1 | grep -v "^Set param\|^Restricted\|^$" ;;
*) sed -n '2,/^cd /p' "$0" | sed '$d' ;;
esac
