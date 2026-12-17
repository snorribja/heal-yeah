"""Split latent_comparison_all_cells.png into three figures for the report:
    latent_umaps_single_space.png   pPCA, scVI, scGen (one latent space per model)
    latent_umaps_z_w.png            DisCoVR z/w and conformal AE z/w (shared z and species w spaces)
    latent_metrics.png              factor analysis, species accuracy and cell type accuracy of all seven spaces
Uses the coordinates, scores and factor tables saved by the all-cells latent comparison run (no refitting).
Run from src/final/tests:  python make_latent_comparison_split.py
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

FINAL_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FINAL_FOLDER / "modules"))
import latent_comparison

RUN_FOLDER = FINAL_FOLDER / "outputs" / "latent_comparison_all_cells"
FIGURE_FOLDER = FINAL_FOLDER / "figures"
SEED = 0
PANEL_SIZE = 2.9          # inches per UMAP panel, same in both UMAP figures
UMAP_FIGURES = {"latent_umaps_single_space.png": ["pPCA", "scVI", "scGen"],
                "latent_umaps_z_w.png": ["DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]}


def plot_umap_figure(coordinates, scores, model_names, file_path):
    count = len(model_names)
    figure = plt.figure(figsize=(PANEL_SIZE * count, PANEL_SIZE * 2 + 1.6))
    grid = GridSpec(3, count, figure=figure, height_ratios=[1, 1, 0.5], hspace=0.06, wspace=0.05)
    axes = [[figure.add_subplot(grid[row, column]) for column in range(count)] for row in range(2)]
    latent_comparison.plot_views(axes, coordinates, model_names, coordinates, scores, seed=SEED)

    # legends get their own row under the panels, so they never cover a panel
    legend_row = grid[2, :].subgridspec(1, 2, width_ratios=[1, 4.5])
    for row, (cell, title, columns) in enumerate([(legend_row[0], "species", 1), (legend_row[1], "cell type", 4)]):
        legend_axis = figure.add_subplot(cell)
        legend_axis.axis("off")
        handles, labels = axes[row][0].get_legend_handles_labels()
        legend_axis.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 1), borderaxespad=0, ncol=columns, frameon=False, markerscale=8,
                           fontsize=7.5, title=title, title_fontsize=8, columnspacing=1.0, handletextpad=0.2)
    figure.savefig(file_path, dpi=250, bbox_inches="tight")
    plt.close(figure)
    print("saved", file_path)


def plot_accuracy_bars(axis, scores, column, title, chance_line=False):
    """One bar per model, labeled underneath; chance_line draws the 0.5 line (two species)."""
    model_names = list(scores.index)
    colors = [latent_comparison.MODEL_COLORS.get(name, "#999999") for name in model_names]
    axis.bar(range(len(model_names)), scores[column], color=colors, width=0.7)
    if chance_line:
        axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    axis.set_xticks(range(len(model_names)), model_names, rotation=35, ha="right", fontsize=8)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("balanced accuracy", fontsize=9)
    axis.set_title(title, loc="left", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)


def plot_metrics_figure(scores, factor_table, file_path):
    """Factor analysis, species and cell type logistic regression accuracy (5 folds), side by side."""
    tables = [rows for _, rows in factor_table.groupby("model", sort=False)]
    figure = plt.figure(figsize=(14, 4.2))
    # columns: factor bars, factor legend, species accuracy, cell type accuracy
    grid = GridSpec(1, 4, figure=figure, width_ratios=[1, 0.3, 0.9, 0.9], wspace=0.35)
    factor_axis = figure.add_subplot(grid[0])
    latent_comparison.plot_factor_bars(factor_axis, tables)
    factor_legend = figure.add_subplot(grid[1])
    factor_legend.axis("off")
    handles, labels = factor_axis.get_legend_handles_labels()
    factor_legend.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(-0.2, 0.5),
                         frameon=False, fontsize=7.5)

    plot_accuracy_bars(figure.add_subplot(grid[2]), scores, "logistic_5_fold",
                       "Species logistic regression accuracy", chance_line=True)
    plot_accuracy_bars(figure.add_subplot(grid[3]), scores, "cell_type_accuracy",
                       "Cell type logistic regression accuracy")
    figure.savefig(file_path, dpi=250, bbox_inches="tight")
    plt.close(figure)
    print("saved", file_path)


def main():
    coordinates = pd.read_csv(RUN_FOLDER / "umap_coordinates.csv", index_col=0)
    scores = pd.read_csv(RUN_FOLDER / "species_separation.csv", index_col=0)
    factor_table = pd.read_csv(RUN_FOLDER / "factor_analysis.csv")
    for file_name, model_names in UMAP_FIGURES.items():
        plot_umap_figure(coordinates, scores, model_names, FIGURE_FOLDER / file_name)
    plot_metrics_figure(scores, factor_table, FIGURE_FOLDER / "latent_metrics.png")


if __name__ == "__main__":
    main()
