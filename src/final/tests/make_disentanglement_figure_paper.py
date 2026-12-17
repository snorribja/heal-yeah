"""Paper figure of the four chosen metrics: explicitness, DCI disentanglement, and the block-level MIG(w;z) and
MIC(w;z) (mutual information gap / completeness) as defined in the DisCoVR paper, Appendix E.
Run from src/final/tests/ after run_explicitness_splits.py and run_block_mic.py.
Writes figures/disentanglement_metrics_paper.png and .pdf."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FOLDER, FIGURES = Path("../outputs/disentanglement"), Path("../figures")
MODELS = ["pPCA", "scVI", "scGen", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]
FACTORS = ["species", "tissue", "cell_type", "phase"]
FACTOR_NAMES = ["species", "tissue", "cell type", "injury phase"]
PAIR_COLORS = {"DisCoVR": "#2a9d55", "conformal AE": "#8e5ab5"}
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), layout="constrained")

# A: explicitness, mean over 20 splits by sample
axis = axes[0, 0]
table = pd.read_csv(FOLDER / "explicitness_splits.csv").pivot_table(index="model", columns="factor", values="explicitness",
                                                                  aggfunc="mean").loc[MODELS, FACTORS].to_numpy()
axis.imshow(table, cmap="Blues", vmin=0.5, vmax=1, aspect="auto")
for (row, column), value in np.ndenumerate(table):
    axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5, color="white" if value > 0.8 else "black")
axis.set_xticks(range(4), FACTOR_NAMES, rotation=30, ha="right", rotation_mode="anchor")
axis.set_yticks(range(len(MODELS)), MODELS)
axis.axhline(2.5, color="white", linewidth=3)
axis.set_title("A. Explicitness", fontsize=8.5, loc="left")

# B: DCI disentanglement, mean and standard deviation over the same splits
axis = axes[0, 1]
scores = pd.read_csv(FOLDER / "dci_splits.csv").groupby("model")["disentanglement"].agg(["mean", "std"]).loc[MODELS]
axis.barh(range(len(MODELS)), scores["mean"], xerr=scores["std"], color="#4a7fb5", height=0.65, capsize=2,
          error_kw=dict(linewidth=0.8))
for position, (value, deviation) in enumerate(scores.to_numpy()):
    axis.text(value + deviation + 0.02, position, f"{value:.2f}", va="center", fontsize=7.5)
axis.set_yticks(range(len(MODELS)), MODELS)
axis.invert_yaxis()
axis.set_xlim(0, 1)
axis.set_title("B. DCI disentanglement", fontsize=8.5, loc="left")

# C, D: block-level MIG(w;z) and MIC(w;z)
blocks = pd.read_csv(FOLDER / "block_mic.csv").groupby(["model", "factor"])[["mig", "mic"]].mean()
for axis, name, neutral, limits, title in [
        (axes[1, 0], "mig", 0, (-1, 1.0), "C. Mutual information gap, MIG(w;z)"),
        (axes[1, 1], "mic", 0.5, (0, 1.0), "D. Mutual information completeness, MIC(w;z)")]:
    for offset, (model, color) in zip([-0.19, 0.19], PAIR_COLORS.items()):
        values = blocks.loc[model].loc[FACTORS, name].to_numpy()
        axis.bar(np.arange(4) + offset, values, 0.36, color=color, label=model)
        gap = 0.015 * (limits[1] - limits[0])
        for position, value in enumerate(values):
            axis.text(position + offset, value + (gap if value >= 0 else -gap), f"{value:.2f}".replace("-", "−"), ha="center",
                      va="bottom" if value >= 0 else "top", fontsize=7, zorder=5,
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    axis.axhline(neutral, color="#666666", linewidth=0.9, zorder=3, linestyle="-" if name == "mig" else "--")
    axis.set_ylim(*limits)
    axis.set_xticks(range(4), ["species", "tissue", "cell type", "phase"])
    axis.set_title(title, fontsize=8.5, loc="left")
axes[1, 1].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
for axis in [axes[0, 1], axes[1, 0], axes[1, 1]]:
    axis.spines[["top", "right"]].set_visible(False)
for ending in ["png", "pdf"]:
    figure.savefig(FIGURES / f"disentanglement_metrics_paper.{ending}", dpi=300, bbox_inches="tight")
