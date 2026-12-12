"""
STEP 8 -- Compare the three encoders against each other, now that all 16 SLMs
have been run against each of them (step7's combined/final_summary.csv must
exist for all three results/<n>_<Encoder>_results folders).

This is a SIMPLIFIED reconstruction of your original results/encoder_comparison/
folder (that upload only contained results, no code, so the exact bootstrap
tests behind cmp_graph5/6/8 couldn't be recovered) -- it gives you the core
model-by-encoder comparison tables and two summary plots, not the full set of
8 original graphs.

Writes results/encoder_comparison/:
  precision_table.csv, recall_table.csv, f1_table.csv, latency_table.csv
  encoders_summary.csv
  comparison_summary.md
  cmp_graph1_encoders_alone.png     (mean precision/recall/f1 per encoder, no SLM)
  cmp_graph2_f1_heatmap.png         (model x encoder F1 heatmap)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ENCODER_DIRS = [
    ("SapBERT", Path("results/1_SapBERT_results")),
    ("BioSyn", Path("results/2_BioSyn_results")),
    ("MedCPT-Query", Path("results/3_MedCPT-Query_results")),
]
OUT = Path("results/encoder_comparison")
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 300, "font.size": 10.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})


def main():
    per_encoder = {}
    encoder_alone = []
    for name, d in ENCODER_DIRS:
        fs = d / "combined" / "final_summary.csv"
        if not fs.exists():
            raise SystemExit(f"Missing {fs}. Run run_all_models.py + step7 for {name} first.")
        per_encoder[name] = pd.read_csv(fs).set_index("model")
        es = json.load(open(d / "encoder" / "encoder_summary.json"))
        encoder_alone.append({"encoder": name, "precision": es["precision"],
                               "recall": es["recall"], "f1": es["f1"]})

    models = sorted(set.intersection(*[set(df.index) for df in per_encoder.values()]))
    print(f"{len(models)} models present for all 3 encoders: {models}")

    for metric in ["precision", "recall", "f1", "median_latency_s"]:
        table = pd.DataFrame({name: per_encoder[name].loc[models, metric] for name, _ in ENCODER_DIRS})
        table.to_csv(OUT / f"{metric.replace('median_latency_s', 'latency')}_table.csv")

    pd.DataFrame(encoder_alone).to_csv(OUT / "encoders_summary.csv", index=False)

    best_by_f1 = {name: per_encoder[name].loc[models, "f1"].idxmax() for name, _ in ENCODER_DIRS}
    lines = [
        "# Encoder comparison summary",
        "",
        f"Models compared across all 3 encoders: {len(models)}",
        "",
        "## Encoder alone (before any SLM filtering)",
        pd.DataFrame(encoder_alone).round(3).to_string(index=False),
        "",
        "## Best SLM per encoder (by F1 after filtering)",
    ]
    for name, _ in ENCODER_DIRS:
        best = best_by_f1[name]
        lines.append(f"  {name}: {best} (F1={per_encoder[name].loc[best, 'f1']:.3f})")
    (OUT / "comparison_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # Graph 1: encoder alone, no SLM
    df = pd.DataFrame(encoder_alone).set_index("encoder")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(df))
    w = 0.25
    for i, (col, color) in enumerate(zip(["precision", "recall", "f1"], [BLUE, ORANGE, GREY])):
        ax.bar(x + (i - 1) * w, df[col], width=w, color=color, label=col.capitalize())
    ax.set_xticks(x, df.index)
    ax.set_ylim(0, 1.02)
    ax.set_title("Encoder alone (no SLM filtering)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "cmp_graph1_encoders_alone.png")
    plt.close(fig)

    # Graph 2: model x encoder F1 heatmap
    f1_table = pd.read_csv(OUT / "f1_table.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(f1_table) + 1.5))
    im = ax.imshow(f1_table.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(f1_table.columns)), f1_table.columns)
    ax.set_yticks(range(len(f1_table.index)), f1_table.index, fontsize=8)
    for r in range(len(f1_table.index)):
        for c in range(len(f1_table.columns)):
            v = f1_table.values[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="F1", fraction=0.04)
    ax.set_title("F1 by model and encoder")
    fig.tight_layout()
    fig.savefig(OUT / "cmp_graph2_f1_heatmap.png")
    plt.close(fig)

    print(f"\nSaved tables and 2 graphs in {OUT}")


if __name__ == "__main__":
    main()
