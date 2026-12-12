"""
STEP 6 -- Score ONE model's disease filtering against ONE encoder's candidates.

GT = direct synonyms + descendant terms. Also reports, per model, whether it
tends to keep synonyms or descendants more often ("preference"): a paired
bootstrap on (desc_recall_after - syn_recall_after) across the 25 diseases.
NOTE: this preference test is a reasonable reconstruction of the column schema
seen in your original results (median_desc_minus_syn, preference, preference_p)
-- the exact original statistical test wasn't in the uploaded zip (results only),
so treat the significance threshold (p<0.05, two-sided bootstrap) as this
project's own choice, not a published method.

Outputs inside <encoder-dir>/models/<model>/:
  slm_scores.csv, slm_summary.json

Also updates, inside <encoder-dir>/combined/ via the shared tracker files:
  <encoder-dir>/all_models_tracker.csv
  <encoder-dir>/all_models_per_disease.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from step5_run_slm import model_dir, model_slug, candidates_path


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


def prf(retrieved: set, gt: set) -> tuple[float, float, float]:
    tp = len(retrieved & gt)
    p = tp / len(retrieved) if retrieved else 0.0
    r = tp / len(gt) if gt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def frac(retrieved: set, part: set) -> float:
    return len(retrieved & part) / len(part) if part else float("nan")


def bootstrap_preference(diffs: list[float], label_a: str, label_b: str,
                          min_n: int = 5, n_boot: int = 2000, seed: int = 0):
    """diffs[i] = split_b_recall[i] - split_a_recall[i] for informative entities only."""
    diffs = [d for d in diffs if not np.isnan(d)]
    n = len(diffs)
    if n < min_n:
        return "not enough informative diseases", None, None
    diffs = np.array(diffs)
    median_diff = float(np.median(diffs))
    rng = np.random.default_rng(seed)
    boot_medians = np.array([np.median(rng.choice(diffs, size=n, replace=True)) for _ in range(n_boot)])
    p = float(2 * min((boot_medians <= 0).mean(), (boot_medians >= 0).mean()))
    if p < 0.05:
        label = f"prefers {label_b}" if median_diff > 0 else f"prefers {label_a}"
    else:
        label = "no clear preference"
    return label, median_diff, p


def compute_rows(encoder_dir: Path, model_dir_path: Path):
    gt_file = json.load(open("ground_truth.json"))
    cands = json.load(open(candidates_path(encoder_dir)))
    slm = json.load(open(model_dir_path / "slm_outputs.json"))

    rows = []
    for query_name, out in slm["diseases"].items():
        g = gt_file[query_name]
        q = norm(g["canonical_name"])
        syn = {norm(t) for t in g["synonyms"]} - {q}
        desc = {norm(t) for t in g["descendant_terms"]} - {q} - syn
        gt = syn | desc
        before = {norm(t) for t in cands[query_name]["candidates"]}
        after = {norm(t) for t in out["accepted"]}

        pb, rb, fb = prf(before, gt)
        pa, ra, fa = prf(after, gt)
        rows.append({
            "disease": g["canonical_name"],
            "gt_size": len(gt), "n_synonyms": len(syn), "n_descendants": len(desc),
            "n_before": len(before), "n_after": len(after),
            "precision_before": pb, "recall_before": rb, "f1_before": fb,
            "precision_after": pa, "recall_after": ra, "f1_after": fa,
            "syn_recall_before": frac(before, syn), "syn_recall_after": frac(after, syn),
            "desc_recall_before": frac(before, desc), "desc_recall_after": frac(after, desc),
            "latency_s": out["latency_s"], "output_tokens": out.get("output_tokens", 0),
            "parse_failures": out.get("parse_failures", 0),
            "invented_strings_removed": out.get("invented_strings_removed", 0),
        })
    return rows, slm


def save_tables(encoder_dir, model_dir_path, rows, slm):
    with open(model_dir_path / "slm_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mean = lambda k: float(np.nanmean([r[k] for r in rows]))
    diffs = [r["desc_recall_after"] - r["syn_recall_after"] for r in rows]
    pref_label, median_diff, p = bootstrap_preference(diffs, "SYNONYMS", "DESCENDANTS")

    summary = {
        "encoder": slm["encoder"], "model": slm["model"], "slug": model_slug(slm["model"]),
        "precision_setting": slm.get("precision", ""), "device": slm["device"],
        "n_diseases": len(rows), "chunk_size": slm["chunk_size"],
        "precision_before": round(mean("precision_before"), 4),
        "recall_before": round(mean("recall_before"), 4),
        "f1_before": round(mean("f1_before"), 4),
        "precision": round(mean("precision_after"), 4),
        "recall": round(mean("recall_after"), 4),
        "f1": round(mean("f1_after"), 4),
        "syn_recall": round(mean("syn_recall_after"), 4),
        "desc_recall": round(mean("desc_recall_after"), 4),
        "mean_candidates": round(mean("n_before"), 2),
        "mean_accepted": round(mean("n_after"), 2),
        "median_latency_s": round(float(np.median([r["latency_s"] for r in rows])), 3),
        "mean_latency_s": round(float(np.mean([r["latency_s"] for r in rows])), 3),
        "total_latency_s": round(float(sum(r["latency_s"] for r in rows)), 3),
        "mean_output_tokens": round(float(np.mean([r["output_tokens"] for r in rows])), 2),
        "parse_failures": int(sum(r["parse_failures"] for r in rows)),
        "invented_removed": int(sum(r["invented_strings_removed"] for r in rows)),
        "model_load_s": slm.get("model_load_s", None),
        "cuda_peak_gb": slm.get("memory", {}).get("cuda_peak_gb", ""),
        "peak_ram_gb": slm.get("memory", {}).get("peak_rss_gb_end", ""),
        "preference": pref_label,
        "median_desc_minus_syn": median_diff,
        "preference_p": p,
    }
    (model_dir_path / "slm_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"MEAN precision: {summary['precision_before']:.3f} -> {summary['precision']:.3f}")
    print(f"MEAN recall:    {summary['recall_before']:.3f} -> {summary['recall']:.3f}")
    print(f"MEAN F1:        {summary['f1_before']:.3f} -> {summary['f1']:.3f}")
    print(f"Preference: {pref_label}")
    print(f"Saved {model_dir_path}/slm_scores.csv and slm_summary.json")
    return summary


def upsert(path: Path, new: pd.DataFrame):
    if path.exists():
        old = pd.read_csv(path)
        if "model" in old.columns:
            old = old[old["model"] != new["model"].iloc[0]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def update_tracker(encoder_dir: Path, rows, summary):
    model = summary["model"]
    upsert(encoder_dir / "all_models_tracker.csv", pd.DataFrame([summary]))
    upsert(encoder_dir / "all_models_per_disease.csv",
           pd.DataFrame([{"encoder": summary["encoder"], "model": model, "slug": summary["slug"], **r}
                         for r in rows]))
    print(f"Updated {encoder_dir}/all_models_tracker.csv and all_models_per_disease.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder-dir", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    encoder_dir = Path(args.encoder_dir)
    model_dir_path = model_dir(encoder_dir, args.model)

    rows, slm = compute_rows(encoder_dir, model_dir_path)
    if not rows:
        raise SystemExit("No disease outputs found to score.")
    summary = save_tables(encoder_dir, model_dir_path, rows, slm)
    update_tracker(encoder_dir, rows, summary)


if __name__ == "__main__":
    main()
