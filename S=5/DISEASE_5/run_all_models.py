"""Run disease filtering (steps 5 + 6) for every model in models.json."""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from step5_run_slm import model_dir

ap = argparse.ArgumentParser()
ap.add_argument("--only", default=None)
ap.add_argument("--max-diseases", type=int, default=None)
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--force", action="store_true", help="re-run models already finished")
args = ap.parse_args()

models = [m["id"] for m in json.load(open("models.json"))["models"]]
if args.only:
    models = [m for m in models if args.only.lower() in m.lower()]

log_path = Path("results/run_log.csv")
log_path.parent.mkdir(exist_ok=True)
new_log = not log_path.exists()
log = open(log_path, "a", newline="")
writer = csv.writer(log)
if new_log:
    writer.writerow(["model", "status", "minutes"])

for n, mid in enumerate(models, 1):
    print(f"\n===== [{n}/{len(models)}] {mid} =====", flush=True)
    d = model_dir(mid)
    if (d / "slm_summary.json").exists() and not args.force and args.max_diseases is None:
        print("already finished -> skipped")
        continue
    t0 = time.time()
    extra = (["--max-diseases", str(args.max_diseases)] if args.max_diseases else []) + \
            (["--dry-run"] if args.dry_run else [])
    r5 = subprocess.run([sys.executable, "step5_run_slm.py", "--model", mid] + extra)
    if r5.returncode == 0:
        r6 = subprocess.run([sys.executable, "step6_score_slm.py", "--model", mid])
        status = "ok" if r6.returncode == 0 else "scoring_failed"
    else:
        status = "skipped_context_too_small" if r5.returncode == 3 else "failed"
    minutes = round((time.time() - t0) / 60, 1)
    print(f"--> {mid}: {status} ({minutes} min)")
    writer.writerow([mid, status, minutes])
    log.flush()

log.close()
print("\nDone. See results/run_log.csv. Next: python3 step7_compare_all_models.py")
