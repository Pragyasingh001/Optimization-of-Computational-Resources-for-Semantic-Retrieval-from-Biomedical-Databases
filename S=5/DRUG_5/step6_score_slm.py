"""
STEP 6 -- Score ONE model's drug-synonym filtering and draw paper-style graphs.

Paper Methods/Fig. 6:
  - before = SapBERT Adaptive-S=5 drug candidate list (unfiltered baseline)
  - after  = strings accepted by the SLM
  - GT     = curated Open Targets drug synonym set only
  - scoring = exact case-insensitive string matching
  - record precision, recall, F1 and latency

Outputs inside results/models/<model>/:
  slm_scores.csv
  slm_summary.json
  graphs/slm_graph1_precision_recall.png      paper Fig. 6G style
  graphs/slm_graph2_per_drug.png
  graphs/slm_graph3_latency.png               paper Fig. 6N style
  graphs/slm_graph4_recall_distribution.png
  graphs/slm_graph5_recall_vs_gt_size.png

Also updates shared trackers:
  results/all_models_tracker.csv
  results/all_models_per_drug.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from step5_run_slm import model_dir, model_slug

RESULTS = Path("results")
MODEL_DIR = RESULTS
OUT = RESULTS / "graphs"

BLUE, ORANGE, INK, MUTED, GREY = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#a3a29c"
plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 300, "font.size": 10.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})

PAPER_SAPBERT_DRUG_RECALL = 0.68


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


def prf(retrieved: set[str], gt: set[str]) -> tuple[float, float, float]:
    tp = len(retrieved & gt)
    p = tp / len(retrieved) if retrieved else 0.0
    r = tp / len(gt) if gt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def compute_rows():
    gt_file = json.load(open("ground_truth.json"))
    cands = json.load(open("candidates_s5.json"))
    slm = json.load(open(MODEL_DIR / "slm_outputs.json"))

    rows = []
    for query_symbol, out in slm["drugs"].items():
        g = gt_file[query_symbol]
        gt = {norm(t) for t in g["gt_synonyms"]}
        before = {norm(t) for t in cands[query_symbol]["candidates"]}
        after = {norm(t) for t in out["accepted"]}

        pb, rb, fb = prf(before, gt)
        pa, ra, fa = prf(after, gt)
        rows.append({
            "drug": query_symbol,
            "chembl_id": g.get("chembl_id", ""),
            "canonical_name": g.get("canonical_name", ""),
            "gt_size": len(gt),
            "n_before": len(before),
            "n_after": len(after),
            "tp_before": len(before & gt),
            "tp_after": len(after & gt),
            "fp_before": len(before - gt),
            "fp_after": len(after - gt),
            "precision_before": pb,
            "recall_before": rb,
            "f1_before": fb,
            "precision_after": pa,
            "recall_after": ra,
            "f1_after": fa,
            "latency_s": out["latency_s"],
            "output_tokens": out.get("output_tokens", 0),
            "parse_failures": out.get("parse_failures", 0),
            "invented_strings_removed": out.get("invented_strings_removed", 0),
        })
    return rows, slm


def save_tables(rows, slm):
    with open(MODEL_DIR / "slm_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mean = lambda k: float(np.nanmean([r[k] for r in rows]))
    summary = {
        "model": slm["model"],
        "device": slm["device"],
        "precision_setting": slm.get("precision", ""),
        "n_drugs": len(rows),
        "chunk_size": slm["chunk_size"],
        "mean_precision_before": round(mean("precision_before"), 4),
        "mean_recall_before": round(mean("recall_before"), 4),
        "mean_f1_before": round(mean("f1_before"), 4),
        "mean_precision_after": round(mean("precision_after"), 4),
        "mean_recall_after": round(mean("recall_after"), 4),
        "mean_f1_after": round(mean("f1_after"), 4),
        "median_latency_s_per_drug": round(float(np.median([r["latency_s"] for r in rows])), 3),
        "mean_latency_s_per_drug": round(float(np.mean([r["latency_s"] for r in rows])), 3),
        "total_inference_s": round(float(sum(r["latency_s"] for r in rows)), 3),
        "total_output_tokens": int(sum(r["output_tokens"] for r in rows)),
        "mean_output_tokens_per_drug": round(float(np.mean([r["output_tokens"] for r in rows])), 1),
        "total_parse_failures": int(sum(r["parse_failures"] for r in rows)),
        "total_invented_strings_removed": int(sum(r["invented_strings_removed"] for r in rows)),
        "model_load_s": slm.get("model_load_s", None),
        "memory": slm.get("memory", {}),
    }
    (MODEL_DIR / "slm_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'drug':16s} {'P before':>8s} {'P after':>8s} {'R before':>8s} {'R after':>8s} {'lat s':>8s}")
    for r in rows:
        print(f"{r['drug']:16s} {r['precision_before']:8.3f} {r['precision_after']:8.3f} "
              f"{r['recall_before']:8.3f} {r['recall_after']:8.3f} {r['latency_s']:8.1f}")
    print(f"\nMEAN precision: {summary['mean_precision_before']:.3f} -> {summary['mean_precision_after']:.3f}")
    print(f"MEAN recall:    {summary['mean_recall_before']:.3f} -> {summary['mean_recall_after']:.3f}")
    print(f"MEAN F1:        {summary['mean_f1_before']:.3f} -> {summary['mean_f1_after']:.3f}")
    print(f"Median latency: {summary['median_latency_s_per_drug']} s/drug")
    print(f"Parse failures: {summary['total_parse_failures']} | invented strings removed: "
          f"{summary['total_invented_strings_removed']}")
    print(f"Saved {MODEL_DIR}/slm_scores.csv and slm_summary.json")
    return summary


def graph1_precision_recall(rows, summary, model_label):
    """Closest individual-model analogue of paper Fig. 6G (SapBERT drugs)."""
    fig, ax = plt.subplots(figsize=(7, 6.2))
    for r in rows:
        ax.plot([r["recall_before"], r["recall_after"]],
                [r["precision_before"], r["precision_after"]],
                color=GREY, linewidth=0.8, zorder=1)
    ax.scatter([r["recall_before"] for r in rows], [r["precision_before"] for r in rows],
               s=28, color=GREY, edgecolor="white", linewidth=1, zorder=2,
               label="Per drug, before")
    ax.scatter([r["recall_after"] for r in rows], [r["precision_after"] for r in rows],
               s=28, color=BLUE, alpha=0.55, edgecolor="white", linewidth=1, zorder=2,
               label="Per drug, after")
    ax.scatter(summary["mean_recall_before"], summary["mean_precision_before"], marker="*", s=320,
               color=INK, edgecolor="white", linewidth=1.5, zorder=4,
               label="SapBERT unfiltered (mean)")
    ax.scatter(summary["mean_recall_after"], summary["mean_precision_after"], s=150, color=BLUE,
               edgecolor="white", linewidth=2, zorder=5, label=f"{model_label} filtered (mean)")
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title=f"Drug candidates: SapBERT (S=5) before vs after {model_label}\nPaper analogue: Fig. 6G")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph1_precision_recall.png")
    plt.close(fig)


def grouped_hbar(ax, labels, a, b, a_label, b_label, a_color, b_color, title):
    y = np.arange(len(labels))
    h = 0.38
    ax.barh(y + h / 2 + 0.01, a, height=h, color=a_color, label=a_label)
    ax.barh(y - h / 2 - 0.01, b, height=h, color=b_color, label=b_label)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.02)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)


def graph2_per_drug(rows, model_label):
    rows = sorted(rows, key=lambda r: r["gt_size"])
    labels = [f"{r['drug']} (|GT|={r['gt_size']})" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.42 * len(rows) + 1.8), sharey=True)
    grouped_hbar(axes[0], labels,
                 [r["precision_before"] for r in rows], [r["precision_after"] for r in rows],
                 "Before (SapBERT)", f"After ({model_label})", GREY, BLUE, "Precision")
    grouped_hbar(axes[1], labels,
                 [r["recall_before"] for r in rows], [r["recall_after"] for r in rows],
                 "Before (SapBERT)", f"After ({model_label})", GREY, BLUE, "Recall")
    fig.suptitle("Per-drug precision and recall, before vs after filtering", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph2_per_drug.png")
    plt.close(fig)


def graph3_latency(rows, model_label):
    lat = np.array([r["latency_s"] for r in rows], float)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    style = dict(widths=0.5, showfliers=False,
                 medianprops={"color": BLUE, "linewidth": 2},
                 boxprops={"color": MUTED}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    try:
        ax.boxplot(lat, orientation="horizontal", **style)
    except TypeError:
        ax.boxplot(lat, vert=False, **style)
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(lat))
    ax.scatter(lat, 1 + jitter, s=26, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    ax.set_yticks([1], [model_label])
    ax.set_xlabel("Latency per drug term (s)")
    ax.set_title(f"Filtering latency per drug (median {np.median(lat):.1f} s)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph3_latency.png")
    plt.close(fig)


def hbox(ax, data, positions, color, widths=0.4):
    style = dict(positions=positions, widths=widths, showfliers=False, patch_artist=True,
                 boxprops={"facecolor": color, "alpha": 0.25, "edgecolor": MUTED},
                 medianprops={"color": color, "linewidth": 2},
                 whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    try:
        return ax.boxplot(data, orientation="horizontal", **style)
    except TypeError:
        return ax.boxplot(data, vert=False, **style)


def graph4_recall_distribution(rows, model_label):
    vals = np.array([r["recall_after"] for r in rows], float)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    hbox(ax, [vals], [1], BLUE)
    jitter = np.random.default_rng(0).uniform(-0.10, 0.10, len(vals))
    ax.scatter(vals, 1 + jitter, s=32, color=BLUE, edgecolor="white", zorder=3)
    ax.text(1.01, 1, f"median {np.median(vals):.2f}\nmean {np.mean(vals):.2f}",
            va="center", fontsize=9, color=MUTED)
    ax.set_yticks([1], [f"Drug recall\n(n={len(vals)} drugs)"])
    ax.set_xlim(-0.02, 1.17)
    ax.set_xticks([0, .2, .4, .6, .8, 1.0])
    ax.set_xlabel("Recall after filtering (one dot = one drug)")
    ax.set_title(f"Spread of drug-synonym recall: {model_label}")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph4_recall_distribution.png")
    plt.close(fig)


def graph5_recall_vs_gt_size(rows, model_label):
    x = np.array([r["gt_size"] for r in rows], float)
    y = np.array([r["recall_after"] for r in rows], float)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(x, y, s=65, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    for r in rows:
        ax.annotate(r["drug"], (r["gt_size"], r["recall_after"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set(xlabel="Drug synonym GT size |GT|", ylabel="Recall after filtering",
           ylim=(-0.02, 1.03), title=f"Does recall change with synonym-set size? {model_label}")
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph5_recall_vs_gt_size.png")
    plt.close(fig)


def flatten_summary(summary: dict) -> dict:
    mem = summary.get("memory", {})
    return {
        "model": summary["model"],
        "slug": model_slug(summary["model"]),
        "precision_setting": summary.get("precision_setting", ""),
        "device": summary["device"],
        "n_drugs": summary["n_drugs"],
        "precision_before": summary["mean_precision_before"],
        "recall_before": summary["mean_recall_before"],
        "f1_before": summary["mean_f1_before"],
        "precision": summary["mean_precision_after"],
        "recall": summary["mean_recall_after"],
        "f1": summary["mean_f1_after"],
        "median_latency_s": summary["median_latency_s_per_drug"],
        "mean_latency_s": summary["mean_latency_s_per_drug"],
        "total_inference_s": summary["total_inference_s"],
        "model_load_s": summary.get("model_load_s", ""),
        "mean_output_tokens": summary["mean_output_tokens_per_drug"],
        "parse_failures": summary["total_parse_failures"],
        "invented_removed": summary["total_invented_strings_removed"],
        "cuda_peak_gb": mem.get("cuda_peak_gb", ""),
        "peak_ram_gb": mem.get("peak_rss_gb_end", ""),
    }


def upsert(path: Path, new: pd.DataFrame):
    if path.exists():
        old = pd.read_csv(path)
        if "model" in old.columns:
            old = old[old["model"] != new["model"].iloc[0]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def update_tracker(rows, summary):
    model = summary["model"]
    upsert(RESULTS / "all_models_tracker.csv", pd.DataFrame([flatten_summary(summary)]))
    upsert(RESULTS / "all_models_per_drug.csv",
           pd.DataFrame([{"model": model, "slug": model_slug(model), **r} for r in rows]))
    print("Updated results/all_models_tracker.csv and results/all_models_per_drug.csv")


def main():
    global MODEL_DIR, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="same Hugging Face id used in step 5")
    args = ap.parse_args()
    MODEL_DIR = model_dir(args.model)
    OUT = MODEL_DIR / "graphs"
    OUT.mkdir(parents=True, exist_ok=True)

    rows, slm = compute_rows()
    if not rows:
        raise SystemExit("No drug outputs found to score.")
    summary = save_tables(rows, slm)
    label = slm["model"].split("/")[-1]
    graph1_precision_recall(rows, summary, label)
    graph2_per_drug(rows, label)
    graph3_latency(rows, label)
    graph4_recall_distribution(rows, label)
    graph5_recall_vs_gt_size(rows, label)
    update_tracker(rows, summary)
    print(f"Saved 5 graphs in {OUT}")


if __name__ == "__main__":
    main()
