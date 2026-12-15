"""Poster Figures 4, 5 and 6 redrawn with the final models (all 128,824 cells, latents of 2026-12-14). Run from src/final/tests/
after run_activation_all_cells.py. Nothing is refit.

The poster used PCA, scGen and Discover from earlier runs. The final runs have pPCA in place of PCA (same activation,
see make_ppca_scvi_figures.py) and DisCoVR z. Figure 7 (decoded vs observed gene sets) needs the decoders, whose weights
were not saved, so it is not redrawn here.

Writes outputs/report_figures/poster_final_models/:
    fig4_activation_heatmap.png          activation per cell type and arm (pPCA, scGen, DisCoVR z)
    fig5_zebrafish_vs_mouse_direction.png  DisCoVR z: zebrafish shift vs mouse regenerating and scarring shifts
    fig6_latent_umaps.png                UMAPs colored by species and cell type, with 5-fold species accuracy
"""
import sys
sys.path.append("../modules")
sys.path.append("../modules/draft")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import preprocess_data
import injury_response
from run_activation_all_cells import OUTPUT_FOLDER as ACTIVATION_FOLDER, ARMS, plot_heatmap

LATENT_COMPARISON_FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells"
FIGURE_FOLDER = preprocess_data.RESULTS_FOLDER / "report_figures" / "poster_final_models"
POSTER_MODELS = ["pPCA", "scGen", "DisCoVR z"]
SEED = 0


def activation_figure():
    pooled = pd.read_csv(ACTIVATION_FOLDER / "activation_pooled.csv")
    pooled_tables = {model_name: table.pivot(index="cell_type", columns="arm", values="activation")
                     .reindex(columns=[label for _, _, label in ARMS])
                     for model_name, table in pooled.groupby("model")}
    plot_heatmap(pooled_tables, FIGURE_FOLDER / "fig4_activation_heatmap.png", models=POSTER_MODELS, title=None)


def direction_figure():
    directions = pd.read_csv(ACTIVATION_FOLDER / "DisCoVR z" / "zebrafish_vs_mouse_direction.csv")
    injury_response.plot_direction(directions, FIGURE_FOLDER / "fig5_zebrafish_vs_mouse_direction.png", model_name="DisCoVR z")
    plt.close("all")


def umap_figure():
    coordinates = pd.read_csv(LATENT_COMPARISON_FOLDER / "umap_coordinates.csv", index_col=0)
    species_accuracy = pd.read_csv(LATENT_COMPARISON_FOLDER / "species_separation.csv").set_index("model")["logistic_5_fold"]

    # species-specific clusters and unassigned cells go into one gray "other" (as on the poster)
    other = "other"
    cell_type = coordinates["cell_type"].astype(str)
    coordinates["cell_type_plot"] = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), other, cell_type)
    distinct_colors = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990",
                       "#9a6324", "#800000", "#808000", "#000075", "#ffe119", "#fabed4", "#aaffc3", "#dcbeff",
                       "#bfef45", "#ffd8b1"]
    named_types = sorted(group for group in coordinates["cell_type_plot"].unique() if group != other)
    type_colors = dict(zip(named_types, distinct_colors))
    type_colors[other] = "#cccccc"
    species_colors = {"mouse": "#7a4fa3", "zebrafish": "#2a9d55"}
    shuffled = coordinates.iloc[np.random.default_rng(SEED).permutation(len(coordinates))]   # no group hidden underneath

    figure, axes = plt.subplots(2, 3, figsize=(8.6, 5.7), gridspec_kw=dict(wspace=0.05, hspace=0.12))
    for column, model_name in enumerate(POSTER_MODELS):
        for row, (color_column, colors) in enumerate([("species", species_colors), ("cell_type_plot", type_colors)]):
            axis = axes[row, column]
            for group, color in sorted(colors.items(), key=lambda pair: pair[0] != other):   # gray "other" underneath
                cells = shuffled[shuffled[color_column].astype(str) == group]
                axis.scatter(cells[f"{model_name}_umap_1"], cells[f"{model_name}_umap_2"], s=0.3, color=color, alpha=0.6,
                             linewidth=0, label=group.replace("_", " "), rasterized=True)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(f"{model_name}\nspecies accuracy {species_accuracy[model_name]:.2f}", fontsize=10)
            if column == 0:
                axis.set_ylabel("colored by species" if row == 0 else "colored by cell type", fontsize=10)

    species_handles, species_labels = axes[0, 0].get_legend_handles_labels()
    type_handles, type_labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(species_handles, species_labels, loc="upper left", bbox_to_anchor=(0.10, 0.08), frameon=False,
                  markerscale=14, fontsize=8, title="species", title_fontsize=9)
    figure.legend(type_handles, type_labels, loc="upper left", bbox_to_anchor=(0.25, 0.08), frameon=False,
                  markerscale=14, fontsize=8, ncol=4, columnspacing=0.8, handletextpad=0.2, title="cell type", title_fontsize=9)
    figure.savefig(FIGURE_FOLDER / "fig6_latent_umaps.png", dpi=600, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
    activation_figure()
    direction_figure()
    umap_figure()
    print("Saved to", FIGURE_FOLDER)
