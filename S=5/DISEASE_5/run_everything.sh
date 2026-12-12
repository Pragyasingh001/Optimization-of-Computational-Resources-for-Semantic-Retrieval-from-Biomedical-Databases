#!/usr/bin/env bash
# Full disease benchmark: shared encoder steps -> all SLMs -> combined comparison.
# Safe to stop and resume. Test loop without loading real SLMs: DRY=1 bash run_everything.sh

cd "$(dirname "$0")" || exit 1
PY=python3; command -v python3 >/dev/null 2>&1 || PY=python
EXTRA=""
[ "$DRY" = "1" ] && EXTRA="--dry-run"

echo "=== Disease ground truth + SapBERT encoder steps ==="
[ -f ground_truth.json ]   || $PY step1_fetch_ground_truth.py    || { echo "step 1 failed"; exit 1; }
[ -f candidate_pool.json ] || $PY step2_build_candidate_pool.py || { echo "step 2 failed"; exit 1; }
[ -f candidates_s5.json ]  || $PY step3_run_encoder.py          || { echo "step 3 failed"; exit 1; }
[ -f results/graphs/encoder_graph2_adaptive_k_vs_gt.png ] || $PY step4_encoder_graphs.py

echo "=== All SLMs, one by one ==="
$PY run_all_models.py $EXTRA

echo "=== Combined comparison ==="
$PY step7_compare_all_models.py

echo "=== Finished. Final table: results/combined/final_summary.csv ==="
