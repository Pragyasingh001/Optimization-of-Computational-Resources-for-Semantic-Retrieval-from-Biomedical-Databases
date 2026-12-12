#!/usr/bin/env bash
# Full disease benchmark: 3 encoders (SapBERT, BioSyn, MedCPT-Query) at S=2,
# each validated by all 16 SLMs, then compared.
# Safe to stop and resume. Test loop without loading real SLMs: DRY=1 bash run_everything.sh

cd "$(dirname "$0")" || exit 1
PY=python3; command -v python3 >/dev/null 2>&1 || PY=python
EXTRA=""
[ "$DRY" = "1" ] && EXTRA="--dry-run"

echo "=== Ground truth (25 diseases) ==="
[ -f ground_truth.json ]   || $PY step1_fetch_ground_truth.py    || { echo "step 1 failed"; exit 1; }
[ -f candidate_pool.json ] || $PY step2_build_candidate_pool.py || { echo "step 2 failed"; exit 1; }

echo "=== All 3 encoders at S=2 ==="
$PY step3_run_encoders.py --S 2

for ENC_DIR in results/1_SapBERT_results results/2_BioSyn_results results/3_MedCPT-Query_results; do
  echo "=== All 16 SLMs against $ENC_DIR ==="
  $PY run_all_models.py --encoder-dir "$ENC_DIR" $EXTRA
  echo "=== Combining $ENC_DIR ==="
  $PY step7_compare_all_models.py --encoder-dir "$ENC_DIR"
done

echo "=== Cross-encoder comparison ==="
$PY step8_compare_encoders.py

echo "=== Finished. See results/<n>_<Encoder>_results/combined/final_summary.csv and results/encoder_comparison/ ==="
