"""Activation heatmap drawn at the real size of a NeurIPS page (5.5 in text width), so no font shrinks in the paper.

Same values, models and cell type order as fig04_activation_heatmap_final_models.png; only the layout changes.
Reads outputs/activation_all_cells/activation_pooled.csv (nothing is refit or recomputed).
Writes figures/fig04_activation_heatmap_paper.pdf and .png. Run from src/final/tests/:
    python make_activation_heatmap_paper.py
In LaTeX: \\includegraphics[width=\\linewidth]{fig04_activation_heatmap_paper.pdf}
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_activation_all_cells import ARMS, MAIN_MODELS, OUTPUT_FOLDER, heatmap_order

FIGURE_FOLDER = OUTPUT_FOLDER.parent.parent / "figures"
WIDTH, HEIGHT = 5.5, 3.65                                  # inches
LEFT, RIGHT, TOP, BOTTOM = 0.305, 0.99, 0.948, 0.17        # panel area, as a fraction of the figure
SMALL, NORMAL = 6, 7                                       # font sizes in points
ARM_LABELS = ["ZF", "MR", "MS"]                             # same order as ARMS; spelled out in the key
ARM_KEY = "ZF  zebrafish regenerating\nMR  mouse regenerating\nMS  mouse scarring"

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42                          # real text in the PDF, not outlines


def run():
    pooled = pd.read_csv(OUTPUT_FOLDER / "activation_pooled.csv")
    arm_order = [label for _, _, label in ARMS]
    tables = {name: pooled[pooled["model"] == name].pivot(index="cell_type", columns="arm", values="activation")
              .reindex(columns=arm_order) for name in MAIN_MODELS}
    cell_types, group_starts = heatmap_order(tables)
    colormap = plt.get_cmap("Blues").copy()
    colormap.set_bad("#eeeeee")

    figure, axes = plt.subplots(1, len(MAIN_MODELS), figsize=(WIDTH, HEIGHT), sharey=True)
    figure.subplots_adjust(left=LEFT, right=RIGHT, top=TOP, bottom=BOTTOM, wspace=0.06)
    for axis, name in zip(axes, MAIN_MODELS):
        table = tables[name].reindex(cell_types)
        scaled = (table / table.max().max()).to_numpy(dtype=float)
        image = axis.imshow(np.ma.masked_invalid(scaled), cmap=colormap, vmin=0, vmax=1, aspect="auto")
        for (row, column), value in np.ndenumerate(table.to_numpy(dtype=float)):
            if np.isfinite(value):
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=SMALL,
                          color="white" if scaled[row, column] > 0.6 else "black")
        axis.set_xticks(range(len(ARM_LABELS)), ARM_LABELS, fontsize=NORMAL)
        axis.set_title(name, fontsize=NORMAL, fontweight="bold", pad=3)
        axis.tick_params(length=0, pad=2)
        axis.spines[:].set_linewidth(0.6)
        for _, start, _ in group_starts[1:]:
            axis.axhline(start - 0.5, color="black", linewidth=0.7)
    axes[0].set_yticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], fontsize=NORMAL)

    # lineage names on the far left, each with a bracket line next to its cell types
    row_height = (TOP - BOTTOM) / len(cell_types)
    figure.canvas.draw()
    label_left = min(label.get_window_extent().x0 for label in axes[0].get_yticklabels()) / figure.bbox.width
    for lineage, start, size in group_starts:
        top, bottom = TOP - start * row_height, TOP - (start + size) * row_height
        figure.add_artist(plt.Line2D([label_left - 0.008] * 2, [top - 0.005, bottom + 0.005], color="black", linewidth=0.7))
        figure.text(label_left - 0.016, (top + bottom) / 2, lineage.replace(" / ", " /\n").replace("neural crest", "neural\ncrest"),
                    ha="right", va="center", fontsize=SMALL + 0.5, fontweight="bold", linespacing=0.95)

    # thin color bar under the panels instead of at the side, so the panels get the full width
    color_axis = figure.add_axes([LEFT + 0.15, 0.088, RIGHT - LEFT - 0.3, 0.018])
    colorbar = figure.colorbar(image, cax=color_axis, orientation="horizontal")
    colorbar.set_label("activation, scaled to each model's largest value", fontsize=NORMAL, labelpad=2)
    colorbar.ax.tick_params(labelsize=SMALL, length=2, pad=1.5)
    colorbar.outline.set_linewidth(0.5)

    figure.text(0.012, 0.112, ARM_KEY, ha="left", va="top", fontsize=SMALL + 0.5, linespacing=1.2)

    for suffix in ["pdf", "png"]:
        figure.savefig(FIGURE_FOLDER / f"fig04_activation_heatmap_paper.{suffix}", dpi=400)
    plt.close(figure)


if __name__ == "__main__":
    run()
