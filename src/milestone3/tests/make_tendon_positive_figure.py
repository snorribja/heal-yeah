"""Poster figure: the adult tendon injury response is larger than the neonatal one, even after the neonatal cells are
drawn down to the adult cell numbers. Made from outputs/draft/tendon/positive_activation_*.csv (tendon_positive.py).

Each panel is one model. For every cell type and day: violin = activation A of 500 size-matched neonatal draws,
black line = neonatal with all cells, red diamond = adult. Run from src/milestone3/tests/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FOLDER = Path("../outputs/draft/tendon")
FIGURE_FOLDER = Path("../outputs/report_figures")
MODELS = ["scGen", "PCA", "Discover"]
CELL_TYPES = ["fibroblast", "endothelial", "all cells"]
DAYS = [3, 14]
NEONATAL_COLOR, ADULT_COLOR = "#2f6fbf", "#c0392b"

plt.rcParams.update({"font.size": 18, "axes.titlesize": 21, "axes.labelsize": 19,
                     "xtick.labelsize": 15, "ytick.labelsize": 16})

summary = pd.read_csv(FOLDER / "positive_activation_size_matched.csv")
draws = pd.read_csv(FOLDER / "positive_activation_draws.csv")
groups = [(cell_type, days) for cell_type in CELL_TYPES for days in DAYS]
labels = [f"{days} dpi" for cell_type, days in groups]

figure, axes = plt.subplots(1, 3, figsize=(24, 7.5))
for axis, model in zip(axes, MODELS):
    for position, (cell_type, days) in enumerate(groups):
        values = draws[(draws["model"] == model) & (draws["cell_type"] == cell_type) & (draws["days"] == days)]["activation"]
        row = summary[(summary["model"] == model) & (summary["cell_type"] == cell_type) & (summary["days"] == days)].iloc[0]
        parts = axis.violinplot(values, [position], widths=0.75, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(NEONATAL_COLOR)
            body.set_alpha(0.45)
        axis.hlines(row["neonatal_activation_all_cells"], position - 0.3, position + 0.3, color="black", linewidth=2.5)
        axis.scatter(position, row["adult_activation"], marker="D", s=150, color=ADULT_COLOR, zorder=3)
    for boundary in [1.5, 3.5]:
        axis.axvline(boundary, color="#bbbbbb", linewidth=1)
    axis.set_xticks(range(len(groups)), labels)
    for number, cell_type in enumerate(CELL_TYPES):
        axis.text(2 * number + 0.5, -0.08, cell_type.capitalize(), transform=axis.get_xaxis_transform(),
                  ha="center", va="top", fontsize=17, fontweight="bold")
    axis.set_ylim(0, None)
    axis.set_title(model, fontweight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#dddddd", linewidth=0.8)
axes[0].set_ylabel("injury activation A")
figure.legend(handles=[Patch(facecolor=NEONATAL_COLOR, alpha=0.45, label="neonatal, drawn down to adult cell numbers (500 draws)"),
                       Line2D([], [], color="black", linewidth=2.5, label="neonatal, all cells"),
                       Line2D([], [], marker="D", color=ADULT_COLOR, linestyle="none", markersize=11, label="adult")],
              loc="lower center", ncol=3, frameon=False, fontsize=16, bbox_to_anchor=(0.5, -0.1))
figure.tight_layout(rect=(0, 0.03, 1, 1))
figure.savefig(FIGURE_FOLDER / "tendon_activation_neonatal_vs_adult.png", dpi=300, bbox_inches="tight")
print("saved", FIGURE_FOLDER / "tendon_activation_neonatal_vs_adult.png")
