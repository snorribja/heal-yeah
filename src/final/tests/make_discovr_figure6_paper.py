"""Our data in the layout of Figure 6 of the DisCoVR paper (arXiv 2506.17182v3). Run from src/final/tests/ after
run_discovr_figure6.py. A, B: UMAPs of the expression data, z and w, by cell type and by species. C: mean and variance of
each gene, observed against reconstructed from z alone (blue) or from z and w (yellow), using counts sampled from the model.
Writes figures/discovr_figure6_paper.png/.pdf."""
import sys
sys.path.append("../modules")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from latent_comparison import CELL_TYPE_COLORS, SPECIES_COLORS

RUN = "../outputs/discovr_figure6/"
cells = pd.read_csv("../outputs/latent_comparison_all_cells/umap_coordinates.csv", index_col=0)
cells = cells.join(pd.read_csv(RUN + "expression_umap.csv", index_col=0).add_prefix("expression_"))
assert cells["expression_umap_1"].notna().all()
cells = cells.sample(frac=1, random_state=0)      # random drawing order, so no group always covers another
cell_type = cells["cell_type"].where(~cells["cell_type"].str.contains("_only_"), "other")
types = sorted(set(cell_type) - {"other"})
type_colors = dict(zip(types, CELL_TYPE_COLORS)) | {"other": "#cccccc"}
NAMES = {"t_nk_cell": "T/NK cell", "b_cell": "B cell", "osteo_chondro": "osteo/chondro", "schwann_neural": "Schwann/neural"}
genes = pd.read_csv(RUN + "gene_moments.csv", index_col=0)

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
figure = plt.figure(figsize=(7.2, 9.6))
grid = figure.add_gridspec(5, 1, height_ratios=[2.2, 0.8, 2.2, 0.3, 2.5], hspace=0.12, left=0.06, right=0.99, top=0.96, bottom=0.05)


def legend(cell, colors, columns):
    axis = figure.add_subplot(cell)
    axis.axis("off")
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.5, color=color) for color in colors.values()]
    axis.legend(handles, [NAMES.get(name, name.replace("_", " ")) for name in colors], loc="center", ncol=columns, frameon=False,
                fontsize=7.5, handletextpad=0.1, columnspacing=1.2)


for row, (letter, colors) in enumerate([("A", cell_type.map(type_colors)), ("B", cells["species"].map(SPECIES_COLORS))]):
    panels = grid[2 * row].subgridspec(1, 3, wspace=0.12)
    for column, (space, title) in enumerate([("expression", "Gene expression"), ("DisCoVR z", "DisCoVR $z$"), ("DisCoVR w", "DisCoVR $w$")]):
        axis = figure.add_subplot(panels[column])
        axis.scatter(cells[f"{space}_umap_1"], cells[f"{space}_umap_2"], c=colors.to_numpy(), s=0.35, linewidths=0, rasterized=True)
        axis.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
        axis.spines[["top", "right"]].set_visible(False)
        if row == 0:
            axis.set_title(title, fontsize=10)
        if column == 0:
            axis.text(-0.14, 1.04, letter, transform=axis.transAxes, fontsize=12, weight="bold")
legend(grid[1], type_colors, 6)
legend(grid[3], SPECIES_COLORS, 2)

panels = grid[4].subgridspec(1, 2, wspace=0.28)
for column, (moment, name) in enumerate([("mean", "mean"), ("variance", "variance")]):
    axis = figure.add_subplot(panels[column])
    observed = genes[f"observed_{moment}"]
    for source, color, label in [("sampled_z", "#1f77dd", "from $z$ alone"), ("sampled_zw", "#f5b700", "from $z$ and $w$")]:
        axis.scatter(observed, genes[f"{source}_{moment}"], s=9, color=color, alpha=0.75, linewidths=0, label=label, rasterized=True)
    limit = 1.05 * genes[[f"{source}_{moment}" for source in ["observed", "sampled_z", "sampled_zw"]]].to_numpy().max()
    axis.plot([0, limit], [0, limit], color="#777777", linewidth=0.8, linestyle="--", zorder=0)
    axis.set(xlim=(0, limit), ylim=(0, limit), xlabel=f"Observed {name}", ylabel=f"Reconstructed {name}")
    axis.spines[["top", "right"]].set_visible(False)
    if column == 0:
        axis.legend(frameon=False, fontsize=8, handletextpad=0.1, markerscale=1.6, loc="upper left")
        axis.text(-0.14, 1.04, "C", transform=axis.transAxes, fontsize=12, weight="bold")
for extension in ["png", "pdf"]:
    figure.savefig(f"../figures/discovr_figure6_paper.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.05)

r = lambda a, b: np.corrcoef(genes[a], genes[b])[0, 1]
for moment in ["mean", "variance", "between"]:
    for source in ["sampled_z", "sampled_zw", "decoded_z", "decoded_zw"]:
        error = (genes[f"{source}_{moment}"] - genes[f"observed_{moment}"]).abs().median()
        print(moment, source, "r", round(r(f"observed_{moment}", f"{source}_{moment}"), 3), "median abs error", round(error, 4),
              "total share", round(genes[f"{source}_{moment}"].sum() / genes[f"observed_{moment}"].sum(), 3))
genes["missing"] = genes["sampled_zw_variance"] - genes["sampled_z_variance"]
top = genes.nlargest(15, "observed_between")
print(top[["observed_variance", "observed_between", "sampled_z_between", "sampled_zw_between", "sampled_z_variance", "sampled_zw_variance"]].round(2).to_string())
print("rank corr missing variance vs species variance", genes["missing"].corr(genes["observed_between"], method="spearman"))
