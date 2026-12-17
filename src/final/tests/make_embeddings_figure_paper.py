"""Embeddings of every model in the layout of Supplementary Figure 6 of the DisCoVR paper (arXiv 2506.17182v2): one block per
model, z on top and w below, colored by cell type (left) and species (right). Models without a z/w split have one row.
Uses the saved UMAP coordinates (no refitting). Run from src/final/tests/. Writes figures/embeddings_all_models_paper.png/.pdf."""
import sys
sys.path.append("../modules")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from latent_comparison import CELL_TYPE_COLORS, SPECIES_COLORS

cells = pd.read_csv("../outputs/latent_comparison_all_cells/umap_coordinates.csv", index_col=0)
cells = cells.sample(frac=1, random_state=0)      # random drawing order, so no group always covers another
cell_type = cells["cell_type"].where(~cells["cell_type"].str.contains("_only_"), "other")
types = sorted(set(cell_type) - {"other"})
type_colors = dict(zip(types, CELL_TYPE_COLORS)) | {"other": "#cccccc"}
point_colors = [cell_type.map(type_colors).to_numpy(), cells["species"].map(SPECIES_COLORS).to_numpy()]
NAMES = {"t_nk_cell": "T/NK cell", "b_cell": "B cell", "osteo_chondro": "osteo/chondro", "schwann_neural": "Schwann/neural"}

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
WIDTH, HEIGHT, PANEL = 7.2, 6.75, 1.12             # inches
figure = plt.figure(figsize=(WIDTH, HEIGHT))


def block(left, top, title, spaces):
    """Panels of one model, touching each other; left and top in inches from the top left corner."""
    figure.text((left + PANEL) / WIDTH, 1 - (top - 0.2) / HEIGHT, title, ha="center", va="bottom", fontsize=9.5, weight="bold")
    for row, (space, label) in enumerate(spaces):
        x, y = cells[f"{space}_umap_1"], cells[f"{space}_umap_2"]
        for column, colors in enumerate(point_colors):
            axis = figure.add_axes([(left + column * PANEL) / WIDTH, 1 - (top + (row + 1) * PANEL) / HEIGHT, PANEL / WIDTH, PANEL / HEIGHT])
            axis.scatter(x, y, c=colors, s=0.25, linewidths=0, rasterized=True)
            axis.set(xticks=[], yticks=[])
            axis.spines[:].set(color="#bbbbbb", linewidth=0.6)
            if row == 0:
                axis.set_title(["cell type", "species"][column], fontsize=7.5, pad=2)
            if column == 0 and label:
                axis.set_ylabel(label, fontsize=10, style="italic", rotation=0, labelpad=7, va="center")


block(1.0, 0.45, "DisCoVR", [("DisCoVR z", "z"), ("DisCoVR w", "w")])
block(4.2, 0.45, "Conformal autoencoder", [("conformal AE z", "z"), ("conformal AE w", "w")])
for left, name in [(0.08, "pPCA"), (2.48, "scVI"), (4.88, "scGen")]:
    block(left, 3.35, name, [(name, "")])


def legend(colors, title, x, columns):
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.5, color=color) for color in colors.values()]
    labels = [NAMES.get(name, name.replace("_", " ")) for name in colors]
    figure.add_artist(figure.legend(handles, labels, title=title, loc="upper left", bbox_to_anchor=(x, 1 - 4.75 / HEIGHT), ncol=columns,
                                    frameon=False, fontsize=7.5, title_fontsize=8.5, handletextpad=0.1, columnspacing=1.0))


legend(type_colors, "Cell type", 0.0, 4)
legend(SPECIES_COLORS, "Species", 0.85, 1)
for extension in ["png", "pdf"]:
    figure.savefig(f"../figures/embeddings_all_models_paper.{extension}", dpi=400, bbox_inches="tight", pad_inches=0.05)
