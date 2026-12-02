"""Poster figure for the held-out Huang lab tendon prediction test, made from the saved summary table
outputs/draft/tendon/directions.csv (no per-cell data is read).

Panel A: how strongly each tendon arm shifts after injury (activation A against the strain's own uninjured sample).
Panel B: the prediction test, cosine with the public mouse regenerating direction minus cosine with the public
         mouse scarring direction. Prediction: neonatal above 0, adult B6 below 0 (the MRL samples are left out).
Rows: fibroblasts (tendon cells) and all cells pooled. Run from src/milestone3/tests/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TABLE = Path("../outputs/draft/tendon/directions.csv")
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)

MODELS = ["scGen", "PCA", "Discover"]
MODEL_COLORS = {"PCA": "#c8632b", "scGen": "#2f6fbf", "Discover": "#2a9d55"}
ARMS = ["B6 neonatal 3 dpi", "B6 neonatal 14 dpi", "B6 adult 3 dpi", "B6 adult 14 dpi"]
ARM_LABELS = ["Neonatal\n3 dpi", "Neonatal\n14 dpi", "Adult\n3 dpi", "Adult\n14 dpi"]
EXPECTED_SHADE = {"regenerating": "#e7f0fa", "scarring": "#fbeee4"}
CELL_TYPES = {"fibroblast": "Fibroblasts (tenocytes)", "all cells": "All cells"}

plt.rcParams.update({"font.size": 18, "axes.titlesize": 21, "axes.labelsize": 19,
                     "xtick.labelsize": 16, "ytick.labelsize": 16})

table = pd.read_csv(TABLE)
expected = table.drop_duplicates("arm").set_index("arm")["expected"]

figure, axes = plt.subplots(2, 2, figsize=(18, 11), sharex=True)
width = 0.26
positions = np.arange(len(ARMS))

for row, (cell_type, cell_label) in enumerate(CELL_TYPES.items()):
    subset = table[table["cell_type"] == cell_type].set_index(["model", "arm"])
    for column, (value_column, title) in enumerate([
            ("activation", "A. Size of injury shift (activation)"),
            ("regenerating_minus_scarring", "B. Prediction test: regenerating minus scarring")]):
        axis = axes[row, column]
        for position, arm in zip(positions, ARMS):
            axis.axvspan(position - 0.5, position + 0.5, color=EXPECTED_SHADE[expected[arm]], zorder=0)
        for offset, model in zip([-width, 0, width], MODELS):
            values = [subset.loc[(model, arm), value_column] for arm in ARMS]
            axis.bar(positions + offset, values, width, color=MODEL_COLORS[model], zorder=2)
        if column == 1:
            axis.axhline(0, color="black", linewidth=1.2, zorder=3)
            axis.set_ylim(-0.2, 0.2)
            axis.set_ylabel("cosine difference")
            axis.text(len(ARMS) - 0.55, 0.185, "closer to regenerating", ha="right", va="top", fontsize=15, style="italic")
            axis.text(len(ARMS) - 0.55, -0.185, "closer to scarring", ha="right", va="bottom", fontsize=15, style="italic")
        else:
            axis.set_ylabel("activation A")
            axis.set_ylim(0, 2.7)
        axis.set_xlim(-0.5, len(ARMS) - 0.5)
        axis.set_xticks(positions, ARM_LABELS)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#cccccc", linewidth=0.8, zorder=1)
        if row == 0:
            axis.set_title(title, loc="left", fontweight="bold")
    axes[row, 0].annotate(cell_label, xy=(-0.2, 0.5), xycoords="axes fraction", rotation=90,
                          ha="center", va="center", fontsize=21, fontweight="bold")

legend_handles = ([Patch(color=MODEL_COLORS[model], label=model) for model in MODELS]
                  + [Patch(facecolor=EXPECTED_SHADE["regenerating"], edgecolor="#999999", label="expected regenerating"),
                     Patch(facecolor=EXPECTED_SHADE["scarring"], edgecolor="#999999", label="expected scarring")])
figure.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=False, fontsize=17,
              bbox_to_anchor=(0.5, -0.01))
figure.tight_layout(rect=(0.02, 0.06, 1, 1))
figure.savefig(FIGURE_FOLDER / "tendon_prediction_poster.png", dpi=300, bbox_inches="tight")
print("saved", FIGURE_FOLDER / "tendon_prediction_poster.png")
