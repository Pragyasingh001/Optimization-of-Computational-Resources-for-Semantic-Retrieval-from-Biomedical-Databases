"""
STEP 7 -- Combine all 16 SLMs for ONE encoder into results/<encoder-dir>/combined/final_summary.csv.
Run once per encoder folder (results/1_SapBERT_results, results/2_BioSyn_results,
results/3_MedCPT-Query_results) -- matches your original per-encoder "combined/" layout.

Reads:
  <encoder-dir>/all_models_tracker.csv
  <encoder-dir>/all_models_per_disease.csv

Writes:
  <encoder-dir>/combined/final_summary.csv  (+ .md)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_all(encoder_dir: Path):
    s_path = encoder_dir / "all_models_tracker.csv"
    p_path = encoder_dir / "all_models_per_disease.csv"
    if s_path.exists() and p_path.exists():
        return pd.read_csv(s_path), pd.read_csv(p_path)

    print("Tracker files not found -> rebuilding from models/*/")
    summ, per = [], []
    for d in sorted((encoder_dir / "models").glob("*/")):
        sj, sc = d / "slm_summary.json", d / "slm_scores.csv"
        if sj.exists() and sc.exists():
            row = json.load(open(sj))
            summ.append(row)
            df = pd.read_csv(sc)
            df.insert(0, "slug", row["slug"])
            df.insert(0, "model", row["model"])
            per.append(df)
    if not summ:
        raise SystemExit("No finished models found. Run step5 + step6 first.")
    return pd.DataFrame(summ), pd.concat(per, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder-dir", required=True)
    args = ap.parse_args()
    encoder_dir = Path(args.encoder_dir)
    out = encoder_dir / "combined"
    out.mkdir(parents=True, exist_ok=True)

    summ, _ = load_all(encoder_dir)
    summ = summ.copy()
    summ["recall_retained"] = summ["recall"] / summ["recall_before"].replace(0, np.nan)
    summ = summ.sort_values(["f1", "precision", "recall"], ascending=False).reset_index(drop=True)
    summ.insert(0, "rank", summ.index + 1)

    cols = ["rank", "slug", "precision", "recall", "f1", "syn_recall", "desc_recall",
            "recall_retained", "mean_candidates", "mean_accepted", "median_latency_s",
            "parse_failures", "precision_setting", "preference"]
    cols = [c for c in cols if c in summ.columns]
    final = summ[cols].rename(columns={"slug": "model"}).round(3)
    final.to_csv(out / "final_summary.csv", index=False)
    try:
        md = final.to_markdown(index=False)
    except ImportError:
        md = final.to_string(index=False)
    (out / "final_summary.md").write_text(md)

    print(final.to_string(index=False))
    print(f"\nSaved {out}/final_summary.csv")


if __name__ == "__main__":
    main()
