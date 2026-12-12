"""
STEP 6 -- Score ONE model's disease synonym/descendant filtering and draw graphs.
Rewritten to the multi-model harness (results/models/<slug>/) and now also updates
the shared cross-model trackers (all_models_tracker.csv, all_models_per_disease.csv),
exactly like the gene and drug pipelines, so step7 can compare all 18 models.

  - before = SapBERT Adaptive-S=5 disease candidate list (unfiltered baseline)
  - after  = strings accepted by the SLM
  - GT     = direct synonyms + descendant terms (Open Targets)
  - scoring = exact case-insensitive string matching
  - record precision, recall, F1 and latency; synonym recall and descendant
    recall are tracked separately (own analysis, not in the paper)

Outputs inside results/models/<model>/:
  slm_scores.csv
  slm_summary.json
  graphs/slm_graph1_precision_recall.png
  graphs/slm_graph2_per_disease.png
  graphs/slm_graph3_latency.png
  graphs/slm_graph4_syn_vs_desc_recall.png

Also updates shared trackers:
  results/all_models_tracker.csv
  results/all_models_per_disease.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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


def compute_rows():
    gt_file = json.load(open("ground_truth.json"))
    cands = json.load(open("candidates_s5.json"))
    slm = json.load(open(MODEL_DIR / "slm_outputs.json"))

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
            "gt_size": len(gt),
            "n_synonyms": len(syn),
            "n_descendants": len(desc),
            "n_before": len(before),
            "n_after": len(after),
            "precision_before": pb, "recall_before": rb, "f1_before": fb,
            "precision_after": pa, "recall_after": ra, "f1_after": fa,
            "syn_recall_before": frac(before, syn), "syn_recall_after": frac(after, syn),
            "desc_recall_before": frac(before, desc), "desc_recall_after": frac(after, desc),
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
        "n_diseases": len(rows),
        "chunk_size": slm["chunk_size"],
        "mean_precision_before": round(mean("precision_before"), 4),
        "mean_recall_before": round(mean("recall_before"), 4),
        "mean_f1_before": round(mean("f1_before"), 4),
        "mean_precision_after": round(mean("precision_after"), 4),
        "mean_recall_after": round(mean("recall_after"), 4),
        "mean_f1_after": round(mean("f1_after"), 4),
        "mean_syn_recall_after": round(mean("syn_recall_after"), 4),
        "mean_desc_recall_after": round(mean("desc_recall_after"), 4),
        "median_latency_s_per_disease": round(float(np.median([r["latency_s"] for r in rows])), 3),
        "mean_latency_s_per_disease": round(float(np.mean([r["latency_s"] for r in rows])), 3),
        "total_inference_s": round(float(sum(r["latency_s"] for r in rows)), 3),
        "total_output_tokens": int(sum(r["output_tokens"] for r in rows)),
        "mean_output_tokens_per_disease": round(float(np.mean([r["output_tokens"] for r in rows])), 1),
        "total_parse_failures": int(sum(r["parse_failures"] for r in rows)),
        "total_invented_strings_removed": int(sum(r["invented_strings_removed"] for r in rows)),
        "model_load_s": slm.get("model_load_s", None),
        "memory": slm.get("memory", {}),
    }
    (MODEL_DIR / "slm_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'disease':32s} {'P before':>8s} {'P after':>8s} {'R before':>8s} {'R after':>8s} {'lat s':>8s}")
    for r in rows:
        print(f"{r['disease'][:32]:32s} {r['precision_before']:8.3f} {r['precision_after']:8.3f} "
              f"{r['recall_before']:8.3f} {r['recall_after']:8.3f} {r['latency_s']:8.1f}")
    print(f"\nMEAN precision: {summary['mean_precision_before']:.3f} -> {summary['mean_precision_after']:.3f}")
    print(f"MEAN recall:    {summary['mean_recall_before']:.3f} -> {summary['mean_recall_after']:.3f}")
    print(f"MEAN F1:        {summary['mean_f1_before']:.3f} -> {summary['mean_f1_after']:.3f}")
    print(f"Synonym recall after: {summary['mean_syn_recall_after']:.3f} | "
          f"Descendant recall after: {summary['mean_desc_recall_after']:.3f}")
    print(f"Median latency: {summary['median_latency_s_per_disease']} s/disease")
    print(f"Parse failures: {summary['total_parse_failures']} | invented strings removed: "
          f"{summary['total_invented_strings_removed']}")
    print(f"Saved {MODEL_DIR}/slm_scores.csv and slm_summary.json")
    return summary


def graph1_precision_recall(rows, summary, model_label):
    fig, ax = plt.subplots(figsize=(7, 6.2))
    for r in rows:
        ax.plot([r["recall_before"], r["recall_after"]],
                [r["precision_before"], r["precision_after"]],
                color=GREY, linewidth=0.8, zorder=1)
    ax.scatter([r["recall_before"] for r in rows], [r["precision_before"] for r in rows],
               s=28, color=GREY, edgecolor="white", linewidth=1, zorder=2,
               label="Per disease, before")
    ax.scatter([r["recall_after"] for r in rows], [r["precision_after"] for r in rows],
               s=28, color=BLUE, alpha=0.55, edgecolor="white", linewidth=1, zorder=2,
               label="Per disease, after")
    ax.scatter(summary["mean_recall_before"], summary["mean_precision_before"], marker="*", s=320,
               color=INK, edgecolor="white", linewidth=1.5, zorder=4,
               label="SapBERT unfiltered (mean)")
    ax.scatter(summary["mean_recall_after"], summary["mean_precision_after"], s=150, color=BLUE,
               edgecolor="white", linewidth=2, zorder=5, label=f"{model_label} filtered (mean)")
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title=f"Disease candidates: SapBERT (S=5) before vs after {model_label}")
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


def graph2_per_disease(rows, model_label):
    rows = sorted(rows, key=lambda r: r["gt_size"])
    labels = [f"{r['disease'][:28]} (|GT|={r['gt_size']})" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.42 * len(rows) + 1.8), sharey=True)
    grouped_hbar(axes[0], labels,
                 [r["precision_before"] for r in rows], [r["precision_after"] for r in rows],
                 "Before (SapBERT)", f"After ({model_label})", GREY, BLUE, "Precision")
    grouped_hbar(axes[1], labels,
                 [r["recall_before"] for r in rows], [r["recall_after"] for r in rows],
                 "Before (SapBERT)", f"After ({model_label})", GREY, BLUE, "Recall")
    fig.suptitle("Per-disease precision and recall, before vs after filtering", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph2_per_disease.png")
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
    ax.set_xlabel("Latency per disease term (s)")
    ax.set_title(f"Filtering latency per disease (median {np.median(lat):.1f} s)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph3_latency.png")
    plt.close(fig)


def graph4_syn_vs_desc(rows, model_label):
    rows = sorted(rows, key=lambda r: r["gt_size"])
    labels = [f"{r['disease'][:28]} (syn={r['n_synonyms']}, desc={r['n_descendants']})" for r in rows]
    syn = [r["syn_recall_after"] for r in rows]
    desc = [0 if np.isnan(r["desc_recall_after"]) else r["desc_recall_after"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.8))
    grouped_hbar(ax, labels, syn, desc, "Direct synonyms", "Descendant terms", BLUE, ORANGE,
                 f"Recall after {model_label}, by relation type")
    for i, r in enumerate(rows):
        if r["n_descendants"] == 0:
            ax.text(0.01, i - 0.2, "no descendants", fontsize=7.5, color=MUTED, va="center")
    fig.tight_layout()
    fig.savefig(OUT / "slm_graph4_syn_vs_desc_recall.png")
    plt.close(fig)


def flatten_summary(summary: dict) -> dict:
    mem = summary.get("memory", {})
    return {
        "model": summary["model"],
        "slug": model_slug(summary["model"]),
        "precision_setting": summary.get("precision_setting", ""),
        "device": summary["device"],
        "n_diseases": summary["n_diseases"],
        "precision_before": summary["mean_precision_before"],
        "recall_before": summary["mean_recall_before"],
        "f1_before": summary["mean_f1_before"],
        "precision": summary["mean_precision_after"],
        "recall": summary["mean_recall_after"],
        "f1": summary["mean_f1_after"],
        "syn_recall": summary["mean_syn_recall_after"],
        "desc_recall": summary["mean_desc_recall_after"],
        "median_latency_s": summary["median_latency_s_per_disease"],
        "mean_latency_s": summary["mean_latency_s_per_disease"],
        "total_inference_s": summary["total_inference_s"],
        "model_load_s": summary.get("model_load_s", ""),
        "mean_output_tokens": summary["mean_output_tokens_per_disease"],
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
    upsert(RESULTS / "all_models_per_disease.csv",
           pd.DataFrame([{"model": model, "slug": model_slug(model), **r} for r in rows]))
    print("Updated results/all_models_tracker.csv and results/all_models_per_disease.csv")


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
        raise SystemExit("No disease outputs found to score.")
    summary = save_tables(rows, slm)
    label = slm["model"].split("/")[-1]
    graph1_precision_recall(rows, summary, label)
    graph2_per_disease(rows, label)
    graph3_latency(rows, label)
    graph4_syn_vs_desc(rows, label)
    update_tracker(rows, summary)
    print(f"Saved 4 graphs in {OUT}")


if __name__ == "__main__":
    main()
