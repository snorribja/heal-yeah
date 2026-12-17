"""Do scGen and DisCoVR find the same gene sets as the observed data? Report figures:
(1) agreement per cell type and arm (Spearman over the 43 Hallmark sets), (2) the top gene sets side by side,
(3) scGen against DisCoVR, and, when the file is there, (4) the gene sets added by the DisCoVR species part w.
Run from src/final/tests/.
    python make_gene_set_figures.py                                      November models: reads
        ../outputs/draft/gene_programs/, writes outputs/report_figures/
    python make_gene_set_figures.py ../outputs/gene_programs_final_models  refit all-cells models: reads that
        folder (from run_gene_programs_final_models.py) and writes the figures into its figures/ subfolder."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

if len(sys.argv) > 1:
    INPUT_FOLDER = Path(sys.argv[1])
    FIGURE_FOLDER = INPUT_FOLDER / "figures"
else:
    INPUT_FOLDER = Path("../outputs/draft/gene_programs")
    FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
# the November files call the model "Discover", the new ones "DisCoVR"; figures always say DisCoVR
DISCOVER_FILE_NAME = "DisCoVR" if (INPUT_FOLDER / "set_scores_by_condition_DisCoVR.csv").exists() else "Discover"
SOURCES = ["observed", "scGen", "Discover"]
FILE_NAMES = {"observed": "observed", "scGen": "scGen", "Discover": DISCOVER_FILE_NAME}
DISPLAY_NAMES = {"observed": "observed", "scGen": "scGen", "Discover": "DisCoVR"}
ARM_NAMES = {"zebrafish_regenerating": "zebrafish regenerating", "mouse_regenerating": "mouse regenerating",
             "mouse_scarring": "mouse scarring"}
PAIR_COLORS = {"scGen vs observed": "#2f6fbf", "Discover vs observed": "#2a9d55", "scGen vs Discover": "#999999"}

scores = {source: pd.read_csv(INPUT_FOLDER / f"set_scores_by_condition_{FILE_NAMES[source]}.csv").set_index(["cell_type", "condition"])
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
shown_in_data = set(groups)
agreement.to_csv(FIGURE_FOLDER / "gene_set_agreement.csv", index=False)

# Figure 1: agreement per cell type and arm
figure, axis = plt.subplots(figsize=(8, 7.5))
for pair, color in PAIR_COLORS.items():
    axis.scatter(agreement[pair], range(len(agreement)), color=color, s=40, zorder=3, label=pair.replace("Discover", "DisCoVR"))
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
shown_groups = [group for group in shown_groups if group in shown_in_data]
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
    axis.set_title(DISPLAY_NAMES[source], fontsize=10, fontweight="bold")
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
axis.text(0.96, 0.04, "DisCoVR closer", fontsize=9, ha="right", va="bottom", color="#666666")
axis.set_xlim(0, 1)
axis.set_ylim(0, 1)
axis.set_aspect("equal")
axis.set_xlabel("DisCoVR vs observed (Spearman)")
axis.set_ylabel("scGen vs observed (Spearman)")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8.5)
figure.savefig(FIGURE_FOLDER / "gene_set_scgen_vs_discover.png", dpi=200, bbox_inches="tight")
plt.close(figure)
print("scGen closer in", scgen_better, "of", len(agreement))

# Figure 4: gene sets added by the DisCoVR species part w (only with the refit models)
species_file = INPUT_FOLDER / "set_scores_by_condition_DisCoVR_species.csv"
if species_file.exists():
    species_scores = pd.read_csv(species_file).set_index(["cell_type", "condition"])
    cell_types_in_both = [cell_type for cell_type in species_scores.index.get_level_values("cell_type").unique()
                          if (cell_type, "zebrafish_regenerating") in species_scores.index
                          and (cell_type, "mouse_regenerating") in species_scores.index]
    shown = [(cell_type, condition) for cell_type in cell_types_in_both for condition in ARM_NAMES
             if (cell_type, condition) in species_scores.index]
    top_sets = list(species_scores.loc[shown].abs().mean().sort_values(ascending=False).index[:12])
    values = species_scores.loc[shown, top_sets].T
    limit = np.nanpercentile(np.abs(values.values), 95)
    figure, axis = plt.subplots(figsize=(1.0 + 0.55 * len(shown), 5.0))
    image = axis.imshow(values.values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(len(shown)), [f"{cell_type.replace('_', ' ')}\n{ARM_NAMES[condition]}" for cell_type, condition in shown],
                    rotation=60, ha="right", fontsize=7.5)
    axis.set_yticks(range(len(top_sets)), top_sets, fontsize=8.5)
    for position in range(1, len(shown)):
        if shown[position][0] != shown[position - 1][0]:
            axis.axvline(position - 0.5, color="black", linewidth=1)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    colorbar.set_label("gene set score of the species part\n(standard errors)", fontsize=8.5)
    axis.set_title("DisCoVR: gene programs added by the species part w after injury", fontsize=10, loc="left")
    figure.savefig(FIGURE_FOLDER / "discover_species_gene_sets.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
    species_scores.loc[shown, top_sets].to_csv(FIGURE_FOLDER / "discover_species_gene_sets.csv")
