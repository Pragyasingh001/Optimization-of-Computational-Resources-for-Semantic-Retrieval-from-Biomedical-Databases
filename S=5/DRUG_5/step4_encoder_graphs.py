"""
STEP 4 -- Drug encoder graphs corresponding to paper Fig. 5F and Fig. 5L/O.

Graph 1: mean recall vs fixed k (paper Fig. 5F; drugs need ~300-475 candidates
         to reach 0.9 recall, depending on encoder)
Graph 2: Adaptive-S=5 candidate count vs |GT| with Pearson r
         (paper SapBERT drugs: r = +0.81, Fig. 5O)

Saves PNGs into results/graphs/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

RESULTS = Path("results")
OUT = RESULTS / "graphs"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, INK, MUTED = "#2a78d6", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 300, "font.size": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})


def graph1_recall_vs_k():
    df = pd.read_csv(RESULTS / "encoder_fixedk_sweep.csv")
    agg = df.groupby("k", as_index=False)["recall"].mean()
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.plot(agg["k"], agg["recall"], color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.axhline(0.9, color=MUTED, linestyle=":", linewidth=1)
    ax.text(agg["k"].max(), 0.91, "0.9 recall", ha="right", fontsize=9, color=MUTED)
    ax.set(
        xlabel="k (fixed retrieval count)",
        ylabel="Recall (mean of 14 drugs)",
        title="SapBERT drug-synonym recall vs fixed k\nOpen Targets synonym ground truth",
        ylim=(0, 1.03),
    )
    fig.tight_layout()
    fig.savefig(OUT / "encoder_graph1_recall_vs_k.png")
    plt.close(fig)
    print("Saved encoder_graph1_recall_vs_k.png")


def graph2_adaptive_k_vs_gt():
    df = pd.read_csv(RESULTS / "encoder_s5.csv")
    x, y = df["gt_size"].to_numpy(float), df["adaptive_k"].to_numpy(float)
    r, _ = stats.pearsonr(x, y)
    slope, intercept, *_ = stats.linregress(x, y)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x, y, s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    for _, row in df.iterrows():
        ax.annotate(row["drug"], (row["gt_size"], row["adaptive_k"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, slope * xs + intercept, color=BLUE, linewidth=1.5, alpha=0.7,
            label=f"SapBERT fit (r = {r:+.2f}; paper r = +0.81)")
    ax.set(
        xlabel="|GT| drug synonyms",
        ylabel="Adaptive-S=5 candidate count",
        title="Drug adaptive candidate count vs synonym-set size",
    )
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "encoder_graph2_adaptive_k_vs_gt.png")
    plt.close(fig)
    print(f"Saved encoder_graph2_adaptive_k_vs_gt.png (Pearson r={r:+.3f}; paper SapBERT=+0.81)")


if __name__ == "__main__":
    graph1_recall_vs_k()
    graph2_adaptive_k_vs_gt()
