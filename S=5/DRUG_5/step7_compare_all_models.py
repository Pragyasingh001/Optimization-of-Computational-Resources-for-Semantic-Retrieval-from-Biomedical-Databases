"""
STEP 7 -- Compare ALL drug-filtering models together.

Reads:
  results/all_models_tracker.csv       one row per model
  results/all_models_per_drug.csv      one row per model x drug

Writes results/combined/:
  final_summary.csv / final_summary.md
  timing_summary.csv / timing_summary.md
  combined_graph1_precision_recall_f1.png
  combined_graph2_latency.png
  combined_graph3_precision_vs_recall.png   closest to paper Fig. 6G
  combined_graph4_recall_distribution.png
  combined_graph5_best_balance.png

For drugs there is NO synonym-vs-descendant comparison: the paper drug ground truth
contains only curated Open Targets synonyms. F1 is therefore used as the quality axis.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from step6_score_slm import flatten_summary

RES = Path("results")
OUT = RES / "combined"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, INK, MUTED, GREY = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#a3a29c"
plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 300, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})


def load_all():
    s_path = RES / "all_models_tracker.csv"
    p_path = RES / "all_models_per_drug.csv"
    if s_path.exists() and p_path.exists():
        return pd.read_csv(s_path), pd.read_csv(p_path)

    print("Tracker files not found -> rebuilding from results/models/*/")
    summ, per = [], []
    for d in sorted((RES / "models").glob("*/")):
        sj, sc = d / "slm_summary.json", d / "slm_scores.csv"
        if sj.exists() and sc.exists():
            row = flatten_summary(json.load(open(sj)))
            summ.append(row)
            df = pd.read_csv(sc)
            df.insert(0, "slug", row["slug"])
            df.insert(0, "model", row["model"])
            per.append(df)
    if not summ:
        raise SystemExit("No finished models found. Run step 5 + step 6 first.")
    return pd.DataFrame(summ), pd.concat(per, ignore_index=True)


def hbox(ax, data, positions, color, widths=0.3):
    style = dict(positions=positions, widths=widths, showfliers=False, patch_artist=True,
                 boxprops={"facecolor": color, "alpha": 0.25, "edgecolor": MUTED},
                 medianprops={"color": color, "linewidth": 2},
                 whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    try:
        ax.boxplot(data, orientation="horizontal", **style)
    except TypeError:
        ax.boxplot(data, vert=False, **style)


def make_timing_summary(summ):
    t = summ[["slug", "n_drugs", "mean_latency_s", "median_latency_s", "total_inference_s", "model_load_s"]].copy()
    t = t.rename(columns={"slug": "model", "mean_latency_s": "mean_s_per_drug",
                          "median_latency_s": "median_s_per_drug"})
    t["total_inference_min"] = t["total_inference_s"] / 60.0
    if "model_load_s" in t:
        t["model_load_min"] = pd.to_numeric(t["model_load_s"], errors="coerce") / 60.0
    else:
        t["model_load_min"] = np.nan
    t = t.drop(columns=["total_inference_s", "model_load_s"])

    # If run_log has wall minutes, attach it. This includes model load + inference + scoring overhead.
    runlog = RES / "run_log.csv"
    if runlog.exists():
        rl = pd.read_csv(runlog)
        if {"model", "minutes"}.issubset(rl.columns):
            rl = rl.drop_duplicates("model", keep="last")[["model", "minutes"]]
            full_to_slug = dict(zip(summ["model"], summ["slug"]))
            rl["model"] = rl["model"].map(full_to_slug).fillna(rl["model"])
            rl = rl.rename(columns={"minutes": "total_wall_min"})
            t = t.merge(rl, on="model", how="left")
    if "total_wall_min" not in t:
        t["total_wall_min"] = np.nan
    return t[["model", "n_drugs", "mean_s_per_drug", "median_s_per_drug",
              "total_inference_min", "model_load_min", "total_wall_min"]]


def main():
    summ, per = load_all()
    summ = summ.copy()
    summ = summ.sort_values(["f1", "precision", "recall"], ascending=False).reset_index(drop=True)
    summ.insert(0, "rank", summ.index + 1)
    order = list(summ["slug"])
    n = len(order)
    ypos = {m: i for i, m in enumerate(reversed(order))}

    cols = ["rank", "slug", "precision", "recall", "f1", "median_latency_s",
            "mean_latency_s", "precision_setting", "parse_failures", "cuda_peak_gb", "peak_ram_gb"]
    cols = [c for c in cols if c in summ.columns]
    final = summ[cols].rename(columns={"slug": "model"}).round(3)
    final.to_csv(OUT / "final_summary.csv", index=False)
    try:
        md = final.to_markdown(index=False)
    except ImportError:
        md = final.to_string(index=False)
    (OUT / "final_summary.md").write_text(md)

    timing = make_timing_summary(summ).round(3)
    timing.to_csv(OUT / "timing_summary.csv", index=False)
    try:
        tmd = timing.to_markdown(index=False)
    except ImportError:
        tmd = timing.to_string(index=False)
    (OUT / "timing_summary.md").write_text(tmd)

    print(final.to_string(index=False))

    # 1. Precision / recall / F1 bars
    fig, ax = plt.subplots(figsize=(8, 0.5 * n + 1.8))
    h = 0.26
    for k, (col, color, label) in enumerate([
        ("precision", BLUE, "Precision"), ("recall", ORANGE, "Recall"), ("f1", GREY, "F1")
    ]):
        ax.barh([ypos[m] + (1 - k) * h for m in summ["slug"]], summ[col],
                height=h, color=color, label=label)
    ax.set_yticks(list(ypos.values()), list(ypos.keys()))
    ax.set_xlim(0, 1.02)
    ax.set_title("Drug synonym filtering: precision, recall and F1\nmodels sorted by F1")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "combined_graph1_precision_recall_f1.png"); plt.close(fig)

    # 2. Latency distribution per drug
    fig, ax = plt.subplots(figsize=(8, 0.5 * n + 1.8))
    rng = np.random.default_rng(0)
    for m in order:
        v = per.loc[per["slug"] == m, "latency_s"].dropna().to_numpy()
        if len(v) == 0:
            continue
        hbox(ax, [v], [ypos[m]], BLUE, widths=0.5)
        ax.scatter(v, ypos[m] + rng.uniform(-0.12, 0.12, len(v)), s=14,
                   color=BLUE, edgecolor="white", zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(list(ypos.values()), list(ypos.keys()))
    ax.set_xlabel("Latency per drug term (s, log scale; hardware may differ between runs)")
    ax.set_title("Inference time per drug (box = middle half, line = median)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "combined_graph2_latency.png"); plt.close(fig)

    # 3. Paper-style precision-recall comparison, closest to Fig. 6G
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.set(xlim=(0, 1.02), ylim=(0, 1.05), xlabel="Recall", ylabel="Precision",
           title="Drug candidates: precision vs recall after SLM filtering\nPaper analogue: Fig. 6G (SapBERT)")
    bad = summ["parse_failures"] >= 5          # many unparseable answers = format failure, not real skill
    ok_df, bad_df = summ[~bad], summ[bad]
    ax.scatter(ok_df["recall"], ok_df["precision"], s=80, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter(bad_df["recall"], bad_df["precision"], s=80, facecolor="white",
               edgecolor=ORANGE, linewidth=1.8, zorder=3)
    # SapBERT baseline: one star, labelled directly (no legend box)
    br, bp = summ.iloc[0]["recall_before"], summ.iloc[0]["precision_before"]
    ax.scatter([br], [bp], marker="*", s=330, color=INK, edgecolor="white", linewidth=1.4, zorder=4)
    ax.annotate("SapBERT before filtering", (br, bp), xytext=(0, -20), textcoords="offset points",
                ha="center", fontsize=9, color=INK, fontweight="bold")
    # label placement without overlaps: try several offsets, keep the first that does not collide
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = []
    offsets = [(7, 5, "left"), (7, -13, "left"), (-7, 5, "right"), (-7, -13, "right"),
               (7, 19, "left"), (7, -27, "left"), (-7, 19, "right"), (-7, -27, "right"),
               (7, 33, "left"), (7, -41, "left"), (-7, 33, "right"), (-7, -41, "right")]
    for _, r in summ.sort_values("precision", ascending=False).iterrows():
        chosen = None
        for dx, dy, ha in offsets:
            t = ax.annotate(r["slug"], (r["recall"], r["precision"]), xytext=(dx, dy),
                            textcoords="offset points", ha=ha, fontsize=8, color=INK)
            box = t.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(box.overlaps(b) for b in placed):
                chosen = box
                break
            t.remove()
        if chosen is None:      # crowded: fall back to the first offset
            dx, dy, ha = offsets[0]
            t = ax.annotate(r["slug"], (r["recall"], r["precision"]), xytext=(dx, dy),
                            textcoords="offset points", ha=ha, fontsize=8, color=INK)
            chosen = t.get_window_extent(renderer)
        placed.append(chosen)
    ax.text(0.99, 0.02, "hollow orange = 5+ unparseable answers (format failure, not a real score)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(); fig.savefig(OUT / "combined_graph3_precision_vs_recall.png"); plt.close(fig)

    # 4. Recall distribution across the 25 drugs for every model
    fig, ax = plt.subplots(figsize=(8, 0.58 * n + 1.8))
    for m in order:
        v = per.loc[per["slug"] == m, "recall_after"].dropna().to_numpy()
        if len(v):
            hbox(ax, [v], [ypos[m]], BLUE, widths=0.42)
            ax.scatter(v, ypos[m] + rng.uniform(-0.08, 0.08, len(v)), s=12,
                       color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(list(ypos.values()), list(ypos.keys()))
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Recall after filtering (one dot = one drug)")
    ax.set_title("Spread of drug-synonym recall across the 25 drugs")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "combined_graph4_recall_distribution.png"); plt.close(fig)

    # 5. Best balance: F1 vs speed
    valid = summ[pd.to_numeric(summ["median_latency_s"], errors="coerce") > 0].copy()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.scatter(valid["median_latency_s"], valid["f1"], s=80, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3)
    for _, r in valid.iterrows():
        ax.annotate(r["slug"], (r["median_latency_s"], r["f1"]), xytext=(5, 4),
                    textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Median latency per drug (s, log scale) - lower is faster")
    ax.set_ylabel("F1 after filtering - higher is better")
    ax.set_title("Best balance: top-left = accurate AND fast")
    fig.tight_layout(); fig.savefig(OUT / "combined_graph5_best_balance.png"); plt.close(fig)

    print(f"\nSaved final summary, timing summary and 5 combined graphs in {OUT}")


if __name__ == "__main__":
    main()
