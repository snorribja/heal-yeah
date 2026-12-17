"""UMAP of every final latent space colored by study (reference figure next to latent_comparison_all_cells.png).

Uses the UMAP coordinates saved by the all-cells latent comparison run, so the panels match that figure exactly.
Run from src/final/tests:  python make_study_umaps.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

FINAL_FOLDER = Path(__file__).resolve().parent.parent
COORDINATES_FILE = FINAL_FOLDER / "outputs" / "latent_comparison_all_cells" / "umap_coordinates.csv"
OUTPUT_FILE = FINAL_FOLDER / "figures" / "latent_umaps_by_study.png"
MODEL_NAMES = ["pPCA", "scVI", "scGen", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]
SEED = 0

# zebrafish studies in greens, mouse studies in purples/reds, so species is still readable at a glance
STUDY_COLORS = {"GSE145980": "#1b7a3e", "GSE137971": "#62c27f", "GSE306419": "#b5d334",
                "GSE153480": "#5b3a8e", "GSE135985": "#b07ad6", "GSE155678": "#d6457a"}


def study_labels(coordinates):
    """Legend text for each study, e.g. 'GSE145980 (zebrafish heart)'."""
    labels = {}
    for study, rows in coordinates.groupby("study"):
        species = rows["species"].iloc[0]
        tissue = rows["tissue"].iloc[0].replace("_", " ")
        labels[study] = f"{study} ({species} {tissue}, {len(rows):,} cells)"
    return labels


def main():
    coordinates = pd.read_csv(COORDINATES_FILE, index_col=0)
    labels = study_labels(coordinates)
    order = np.random.default_rng(SEED).permutation(len(coordinates))   # random draw order so no study hides another
    studies = coordinates["study"].astype(str).to_numpy()[order]

    figure = plt.figure(figsize=(16, 3.6))
    grid = GridSpec(2, len(MODEL_NAMES), figure=figure, height_ratios=[1, 0.22], hspace=0.04, wspace=0.05)
    for column, model_name in enumerate(MODEL_NAMES):
        axis = figure.add_subplot(grid[0, column])
        x = coordinates[f"{model_name}_umap_1"].to_numpy()[order]
        y = coordinates[f"{model_name}_umap_2"].to_numpy()[order]
        for study, color in STUDY_COLORS.items():
            chosen = studies == study
            axis.scatter(x[chosen], y[chosen], s=0.6, color=color, alpha=0.8, linewidth=0, rasterized=True,
                         label=labels[study])
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(model_name, fontsize=9)
        if column == 0:
            axis.set_ylabel("UMAP, by study", fontsize=9)

    # legend in its own row under the panels, so it never covers a panel
    legend_axis = figure.add_subplot(grid[1, :])
    legend_axis.axis("off")
    handles, legend_labels = axis.get_legend_handles_labels()
    legend_axis.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1), borderaxespad=0, ncol=3, frameon=False, markerscale=8, fontsize=8,
                       title="study", title_fontsize=8.5, columnspacing=1.5, handletextpad=0.2)
    figure.savefig(OUTPUT_FILE, dpi=250, bbox_inches="tight")
    print("saved", OUTPUT_FILE)


if __name__ == "__main__":
    main()
