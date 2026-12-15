"""Figure of the disentanglement metrics: MIG, DCI and the block-level z/w split. Run from src/final/tests/."""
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

figure, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[4, 4, 1.4, 3.2], wspace=0.55))


def heatmap(axis, table, title, show_rows=True):
    image = axis.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=0.5, aspect="auto")
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            value = table.iloc[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if value > 0.3 else "black")
    axis.set_xticks(range(table.shape[1]), FACTOR_NAMES if table.shape[1] == 4 else [""], fontsize=8, rotation=30, ha="right")
    axis.set_yticks(range(table.shape[0]), MODELS if show_rows else [""] * table.shape[0], fontsize=9)
    axis.set_title(title, fontsize=9.5)
    return image


heatmap(axes[0], mig, "A. MIG per factor\n(1 = one dimension holds the factor)")
heatmap(axes[1], completeness, "B. DCI completeness per factor\n(1 = factor held by few dimensions)")
image = heatmap(axes[2], disentanglement.to_frame(), "C. DCI\ndisentanglement", show_rows=False)
axes[2].set_xticks([])
colorbar = figure.colorbar(image, ax=axes[:3], fraction=0.015, pad=0.02)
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
figure.savefig(FOLDER / "disentanglement_metrics.png", dpi=200, bbox_inches="tight")
print("saved", FOLDER / "disentanglement_metrics.png")
