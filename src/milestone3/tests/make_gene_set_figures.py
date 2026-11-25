"""Do scGen and Discover find the same gene sets as the observed data? Two report figures:
(1) agreement per cell type and arm (Spearman over the 43 Hallmark sets), (2) the top gene sets side by side.
Run from src/milestone3/tests/; reads ../outputs/draft/gene_programs/ and writes outputs/report_figures/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

outputs = "../outputs"
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
SOURCES = ["observed", "scGen", "Discover"]
ARM_NAMES = {"zebrafish_regenerating": "zebrafish regenerating", "mouse_regenerating": "mouse regenerating",
             "mouse_scarring": "mouse scarring"}
PAIR_COLORS = {"scGen vs observed": "#2f6fbf", "Discover vs observed": "#2a9d55", "scGen vs Discover": "#999999"}

scores = {source: pd.read_csv(f"{outputs}/draft/gene_programs/set_scores_by_condition_{source}.csv").set_index(["cell_type", "condition"])
          for source in SOURCES}
groups = list(scores["observed"].index)


def top_sets(values, number=5):
    return set(values.abs().sort_values(ascending=False).index[:number])


rows = []
for group in groups:
    observed, scgen, discover = [scores[source].loc[group] for source in SOURCES]
    rows.append({"cell_type": group[0], "condition": group[1],
                 "scGen vs observed": spearmanr(observed, scgen)[0],
                 "Discover vs observed": spearmanr(observed, discover)[0],
                 "scGen vs Discover": spearmanr(scgen, discover)[0],
                 "top 5 shared, scGen vs observed": len(top_sets(observed) & top_sets(scgen)),
                 "top 5 shared, Discover vs observed": len(top_sets(observed) & top_sets(discover))})
agreement = pd.DataFrame(rows).sort_values("scGen vs observed").reset_index(drop=True)
agreement.to_csv(FIGURE_FOLDER / "gene_set_agreement.csv", index=False)

# Figure 1: agreement per cell type and arm
figure, axis = plt.subplots(figsize=(8, 7.5))
for pair, color in PAIR_COLORS.items():
    axis.scatter(agreement[pair], range(len(agreement)), color=color, s=40, zorder=3, label=pair)
    axis.axvline(agreement[pair].median(), color=color, linewidth=1, linestyle="--", zorder=1)
labels = [f"{cell_type.replace('_', ' ')} | {ARM_NAMES[condition]}" for cell_type, condition in zip(agreement["cell_type"], agreement["condition"])]
axis.set_yticks(range(len(agreement)), labels, fontsize=8.5)
axis.set_xlim(-0.1, 1.0)
axis.set_xlabel("Spearman correlation of the 43 Hallmark gene set scores")
axis.grid(axis="x", color="#eeeeee")
axis.set_axisbelow(True)
axis.set_title("Do the models find the same gene sets as the observed data? (dashed = median)", fontsize=10, loc="left")
axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
figure.savefig(FIGURE_FOLDER / "gene_set_agreement.png", dpi=200, bbox_inches="tight")
plt.close(figure)

# Figure 2: top gene sets side by side for the mouse stromal cells (where all three agree) and two groups where they do not
shown_groups = [("fibroblast", "mouse_regenerating"), ("fibroblast", "mouse_scarring"), ("fibroblast", "zebrafish_regenerating"),
                ("endothelial", "mouse_regenerating"), ("mural", "mouse_regenerating"),
                ("macrophage", "mouse_regenerating"), ("dendritic_cell", "mouse_regenerating"), ("b_cell", "zebrafish_regenerating")]
observed_shown = scores["observed"].loc[shown_groups]
# the 12 sets that move most in the observed data across these groups
gene_sets = list(observed_shown.abs().mean().sort_values(ascending=False).index[:12])

figure, axes = plt.subplots(1, 3, figsize=(13, 5.4), sharey=True, gridspec_kw=dict(wspace=0.06))
for axis, source in zip(axes, SOURCES):
    values = scores[source].loc[shown_groups, gene_sets].T
    values = values / values.abs().max(axis=0)          # each column scaled to its largest change, since the models use different scales
    image = axis.imshow(values.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(shown_groups)), [f"{cell_type.replace('_', ' ')}\n{ARM_NAMES[condition]}" for cell_type, condition in shown_groups],
                    rotation=60, ha="right", fontsize=7.5)
    axis.set_title(source, fontsize=10, fontweight="bold")
    axis.axvline(4.5, color="black", linewidth=1.2)
axes[0].set_yticks(range(len(gene_sets)), gene_sets, fontsize=8.5)
colorbar = figure.colorbar(image, ax=axes, fraction=0.02, pad=0.015)
colorbar.set_label("gene set change after injury\n(scaled to the largest in each column)", fontsize=8.5)
figure.savefig(FIGURE_FOLDER / "gene_set_comparison.png", dpi=200, bbox_inches="tight")
plt.close(figure)
print(agreement.drop(columns=["cell_type", "condition"]).median().round(2))

# Figure 3: scGen against Discover, one point per cell type and arm; points above the line = scGen closer to the observed data
ARM_COLORS = {"zebrafish_regenerating": "#2a9d55", "mouse_regenerating": "#2f6fbf", "mouse_scarring": "#c8632b"}
scgen_better = int((agreement["scGen vs observed"] > agreement["Discover vs observed"]).sum())
figure, axis = plt.subplots(figsize=(4.6, 4.4))
axis.plot([0, 1], [0, 1], color="#888888", linewidth=1, linestyle="--", zorder=1)
axis.fill_between([0, 1], [0, 1], [1, 1], color="#2f6fbf", alpha=0.06, zorder=0)
for condition, color in ARM_COLORS.items():
    rows = agreement[agreement["condition"] == condition]
    axis.scatter(rows["Discover vs observed"], rows["scGen vs observed"], color=color, s=36, edgecolor="black", linewidth=0.4,
                 zorder=3, label=ARM_NAMES[condition])
axis.text(0.03, 0.42, "scGen closer", fontsize=9, va="top", color="#2f6fbf")
axis.text(0.96, 0.04, "Discover closer", fontsize=9, ha="right", va="bottom", color="#666666")
axis.set_xlim(0, 1)
axis.set_ylim(0, 1)
axis.set_aspect("equal")
axis.set_xlabel("Discover vs observed (Spearman)")
axis.set_ylabel("scGen vs observed (Spearman)")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8.5)
figure.savefig(FIGURE_FOLDER / "gene_set_scgen_vs_discover.png", dpi=200, bbox_inches="tight")
plt.close(figure)
print("scGen closer in", scgen_better, "of", len(agreement))
