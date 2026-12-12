"""Run disease filtering (steps 5 + 6) for every one of the 16 SLMs in models.json,
against ONE encoder's candidates. Run this once per encoder folder:

  python3 run_all_models.py --encoder-dir results/1_SapBERT_results
  python3 run_all_models.py --encoder-dir results/2_BioSyn_results
  python3 run_all_models.py --encoder-dir results/3_MedCPT-Query_results
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from step5_run_slm import model_dir

ap = argparse.ArgumentParser()
ap.add_argument("--encoder-dir", required=True)
ap.add_argument("--only", default=None)
ap.add_argument("--max-diseases", type=int, default=None)
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--force", action="store_true", help="re-run models already finished")
args = ap.parse_args()
encoder_dir = Path(args.encoder_dir)

models = [m["id"] for m in json.load(open("models.json"))["models"]]
if args.only:
    models = [m for m in models if args.only.lower() in m.lower()]

log_path = encoder_dir / "run_log.csv"
log_path.parent.mkdir(exist_ok=True)
new_log = not log_path.exists()
log = open(log_path, "a", newline="")
writer = csv.writer(log)
if new_log:
    writer.writerow(["model", "status", "minutes"])

for n, mid in enumerate(models, 1):
    print(f"\n===== [{n}/{len(models)}] {mid} ({encoder_dir.name}) =====", flush=True)
    d = model_dir(encoder_dir, mid)
    if (d / "slm_summary.json").exists() and not args.force and args.max_diseases is None:
        print("already finished -> skipped")
        continue
    t0 = time.time()
    extra = (["--max-diseases", str(args.max_diseases)] if args.max_diseases else []) + \
            (["--dry-run"] if args.dry_run else [])
    r5 = subprocess.run([sys.executable, "step5_run_slm.py", "--encoder-dir", str(encoder_dir),
                         "--model", mid] + extra)
    if r5.returncode == 0:
        r6 = subprocess.run([sys.executable, "step6_score_slm.py", "--encoder-dir", str(encoder_dir),
                             "--model", mid])
        status = "ok" if r6.returncode == 0 else "scoring_failed"
    else:
        status = "skipped_context_too_small" if r5.returncode == 3 else "failed"
    minutes = round((time.time() - t0) / 60, 1)
    print(f"--> {mid}: {status} ({minutes} min)")
    writer.writerow([mid, status, minutes])
    log.flush()

log.close()
print(f"\nDone. See {log_path}. Next: python3 step7_compare_all_models.py --encoder-dir {encoder_dir}")
