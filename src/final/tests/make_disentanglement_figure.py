"""Figure of the disentanglement metrics: MIG, DCI, the block-level z/w split, explicitness and modularity.
Run from src/final/tests/ after run_disentanglement_metrics.py."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../outputs/disentanglement")
MODELS = ["pPCA", "scVI", "scGen", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]
FACTORS = ["species", "tissue", "cell_type", "phase"]
FACTOR_NAMES = ["species", "tissue", "cell type", "injury phase"]

mig = pd.read_csv(FOLDER / "mig.csv").pivot(index="model", columns="factor", values="mig").loc[MODELS, FACTORS]
dci = pd.read_csv(FOLDER / "dci.csv")
completeness = dci.pivot(index="model", columns="factor", values="completeness").loc[MODELS, FACTORS]
disentanglement = dci.groupby("model")["disentanglement"].first().loc[MODELS]
block = pd.read_csv(FOLDER / "block.csv")
explicitness = pd.read_csv(FOLDER / "explicitness.csv").pivot(index="model", columns="factor",
                                                              values="explicitness").loc[MODELS, FACTORS]
modularity = pd.read_csv(FOLDER / "modularity.csv").groupby("model")[["modularity", "modularity_normalised"]].mean().loc[MODELS]

figure = plt.figure(figsize=(17, 10))
top_row, bottom_row = figure.subfigures(2, 1, height_ratios=[1, 1], hspace=0.08)
axes = top_row.subplots(1, 4, gridspec_kw=dict(width_ratios=[4, 4, 1.4, 3.2], wspace=0.55))
bottom_axes = bottom_row.subplots(1, 2, gridspec_kw=dict(width_ratios=[4, 5], wspace=0.6))


def heatmap(axis, table, title, show_rows=True, lowest=0, highest=0.5):
    image = axis.imshow(table.to_numpy(), cmap="Blues", vmin=lowest, vmax=highest, aspect="auto")
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            value = table.iloc[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if value > lowest + 0.6 * (highest - lowest) else "black")
    axis.set_xticks(range(table.shape[1]), FACTOR_NAMES if table.shape[1] == 4 else [""], fontsize=8, rotation=30, ha="right")
    axis.set_yticks(range(table.shape[0]), MODELS if show_rows else [""] * table.shape[0], fontsize=9)
    axis.set_title(title, fontsize=9.5)
    return image


heatmap(axes[0], mig, "A. MIG per factor\n(1 = one dimension holds the factor)")
heatmap(axes[1], completeness, "B. DCI completeness per factor\n(1 = factor held by few dimensions)")
image = heatmap(axes[2], disentanglement.to_frame(), "C. DCI\ndisentanglement", show_rows=False)
axes[2].set_xticks([])
colorbar = top_row.colorbar(image, ax=axes[:3], fraction=0.015, pad=0.02)
colorbar.set_label("score (colour capped at 0.5)", fontsize=8)

axis = axes[3]
width = 0.38
for offset, (model, color) in zip([-width / 2, width / 2], [("DisCoVR", "#2a9d55"), ("conformal AE", "#8e5ab5")]):
    shares = block[block["model"] == model].set_index("factor").loc[FACTORS, "share_in_w"]
    bars = axis.bar(np.arange(4) + offset, shares, width, color=color, label=model)
    for bar, value in zip(bars, shares):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", fontsize=7.5)
axis.axhline(0.5, color="#999999", linewidth=1, linestyle="--")
axis.set_xticks(range(4), FACTOR_NAMES, fontsize=8, rotation=30, ha="right")
axis.set_ylim(0, 1.05)
axis.set_ylabel("share of importance in w", fontsize=8.5)
axis.set_title("D. Block level: how much of each factor\nsits in w (species should be near 1)", fontsize=9.5)
axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
axis.spines[["top", "right"]].set_visible(False)

image = heatmap(bottom_axes[0], explicitness, "E. Explicitness per factor (Ridgeway and Mozer 2018)\n"
                "(ROC AUC of a linear read-out; 1 = linear, 0.5 = chance)", lowest=0.5, highest=1)
colorbar = bottom_row.colorbar(image, ax=bottom_axes[0], fraction=0.04, pad=0.03)
colorbar.set_label("mean ROC AUC", fontsize=8)

axis = bottom_axes[1]
width = 0.38
positions = np.arange(len(MODELS))
for offset, column, label, color in [(-width / 2, "modularity", "mutual information as published", "#4a7fb5"),
                                     (width / 2, "modularity_normalised", "mutual information / factor entropy", "#e08a3c")]:
    bars = axis.bar(positions + offset, modularity[column], width, color=color, label=label)
    for bar, value in zip(bars, modularity[column]):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center", fontsize=7.5)
axis.set_xticks(positions, MODELS, fontsize=8, rotation=30, ha="right")
axis.set_ylim(0, 1.08)
axis.set_ylabel("modularity (mean over dimensions)", fontsize=8.5)
axis.set_title("F. Modularity (Ridgeway and Mozer 2018)\n(1 = each dimension carries one factor only)", fontsize=9.5)
axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False, fontsize=8)
axis.spines[["top", "right"]].set_visible(False)
figure.savefig(FOLDER / "disentanglement_metrics.png", dpi=200, bbox_inches="tight")
print("saved", FOLDER / "disentanglement_metrics.png")
