"""Poster figure: accuracy of each way of calling healing vs scarring, on the public mouse studies (leave one study
out) and on the held-out tendon data. Made from outputs/draft/tendon/method_comparison.csv (tendon_methods.py).
Per-cell-type calls only; 95% Wilson intervals; the dashed line is chance (50%). Run from src/milestone3/tests/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

TABLE = Path("../outputs/draft/tendon/method_comparison.csv")
FIGURE_FOLDER = Path("../outputs/report_figures")
MODELS = ["scGen", "PCA", "Discover"]
MODEL_COLORS = {"PCA": "#c8632b", "scGen": "#2f6fbf", "Discover": "#2a9d55"}
METHODS = ["cosine difference", "difference axis", "cosine difference, phase matched",
           "difference axis, phase matched", "classifier"]
METHOD_LABELS = ["Cosine\ndifference\n(original)", "Difference\naxis", "Cosine\ndifference,\nphase matched",
                 "Difference\naxis, phase\nmatched", "Cell\nclassifier"]
PANELS = [("public (leave one study out)", "A. Public mouse studies (leave one study out)"),
          ("tendon", "B. Held-out tendon (neonatal vs adult)")]

plt.rcParams.update({"font.size": 18, "axes.titlesize": 21, "axes.labelsize": 19,
                     "xtick.labelsize": 15, "ytick.labelsize": 16})

table = pd.read_csv(TABLE)
table = table[table["level"] == "per cell type"]

figure, axes = plt.subplots(1, 2, figsize=(22, 8.5), sharey=True)
width = 0.27
positions = np.arange(len(METHODS))
for axis, (data_name, title) in zip(axes, PANELS):
    subset = table[table["data"] == data_name]
    for offset, model in zip([-width, 0, width], MODELS):
        rows = subset[subset["model"] == model].set_index("method").loc[METHODS]
        accuracy = 100 * rows["accuracy"].fillna(0)
        axis.bar(positions + offset, accuracy, width, color=MODEL_COLORS[model], zorder=2)
        axis.errorbar(positions + offset, accuracy,
                      yerr=[100 * (rows["accuracy"] - rows["lower_95"]).fillna(0),
                            100 * (rows["upper_95"] - rows["accuracy"]).fillna(0)],
                      fmt="none", ecolor="black", capsize=4, linewidth=1.2, zorder=3)
        for position, (_, row) in zip(positions + offset, rows.iterrows()):
            axis.text(position, 2, f"{row['correct']}/{row['total']}", rotation=90, ha="center", va="bottom",
                      fontsize=12, color="white", fontweight="bold", zorder=4)
    axis.axhline(50, color="black", linestyle="--", linewidth=1.5, zorder=3)
    axis.set_xticks(positions, METHOD_LABELS)
    axis.set_ylim(0, 105)
    axis.set_title(title, loc="left", fontweight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#cccccc", linewidth=0.8, zorder=1)
axes[0].set_ylabel("calls correct (%)")
figure.legend(handles=[Patch(color=MODEL_COLORS[model], label=model) for model in MODELS]
              + [Line2D([], [], color="black", linestyle="--", label="chance (50%)")],
              loc="lower center", ncol=4, frameon=False, fontsize=17, bbox_to_anchor=(0.5, -0.06))
figure.tight_layout(rect=(0, 0.02, 1, 1))
figure.savefig(FIGURE_FOLDER / "tendon_method_comparison.png", dpi=300, bbox_inches="tight")
print("saved", FIGURE_FOLDER / "tendon_method_comparison.png")
