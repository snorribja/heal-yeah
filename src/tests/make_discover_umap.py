import sys
sys.path.append("../modules")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc

import preprocess_data
import test_data
import discover

SEED = 0
MAX_CELLS_PER_SAMPLE = 500
NUMBER_OF_GENES = 2000

output_folder = preprocess_data.RESULTS_FOLDER / "discover_test"
output_folder.mkdir(parents=True, exist_ok=True)

if "--replot" in sys.argv:
    coordinates = pd.read_csv(output_folder / "discover_z_umap.csv", index_col=0)
else:
    studies = test_data.load_studies(preprocess_data.ACCESSIONS, MAX_CELLS_PER_SAMPLE, SEED)
    both_species = test_data.both_species(studies, NUMBER_OF_GENES)
    discover_model = discover.Discover().fit(both_species, seed=SEED)
    both_species.obsm["discover_z"] = discover_model.embed(both_species)
    sc.pp.neighbors(both_species, use_rep="discover_z", transformer="sklearn", random_state=SEED)
    sc.tl.umap(both_species, random_state=SEED)
    coordinates = both_species.obs[["species", "study", "cell_type", "injured"]].copy()
    coordinates["umap_1"] = both_species.obsm["X_umap"][:, 0]
    coordinates["umap_2"] = both_species.obsm["X_umap"][:, 1]
    coordinates.to_csv(output_folder / "discover_z_umap.csv")
print("cells:", len(coordinates))

OTHER = "other"
OTHER_COLOR = "#cccccc"
cell_type = coordinates["cell_type"].astype(str)
coordinates["cell_type_plot"] = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
DISTINCT_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990",
                   "#9a6324", "#800000", "#808000", "#000075", "#ffe119", "#fabed4", "#aaffc3", "#dcbeff",
                   "#bfef45", "#ffd8b1"]

figure, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(wspace=0.75))
for axis, column in zip(axes, ["species", "cell_type_plot"]):
    if column == "species":
        groups = sorted(coordinates[column].astype(str).unique())
        colors = ["#7a4fa3", "#2a9d55"]
    else:
        counts = coordinates[column].value_counts()
        named = [group for group in counts.index if group != OTHER]
        if len(named) > len(DISTINCT_COLORS):
            raise ValueError(f"{len(named)} cell types but only {len(DISTINCT_COLORS)} distinct colours")
        by_count = dict(zip(named, DISTINCT_COLORS))
        groups = sorted(named) + ([OTHER] if OTHER in counts.index else [])
        colors = [by_count.get(group, OTHER_COLOR) for group in groups]
    order = np.random.default_rng(SEED).permutation(len(coordinates))
    shuffled = coordinates.iloc[order]
    for group, color in sorted(zip(groups, colors), key=lambda pair: pair[0] != OTHER):
        rows = shuffled[shuffled[column].astype(str) == group]
        axis.scatter(rows["umap_1"], rows["umap_2"], s=2, color=color, alpha=0.8, linewidth=0,
                     label=group.replace("_", " "), rasterized=True, zorder=1 if group == OTHER else 2)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.set_title("colored by " + ("species" if column == "species" else "cell type"))
    handles, labels = axis.get_legend_handles_labels()
    legend_order = sorted(range(len(labels)), key=lambda number: (labels[number] == OTHER, labels[number]))
    axis.legend([handles[number] for number in legend_order], [labels[number] for number in legend_order], loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, markerscale=5,
                fontsize=8, ncol=1 if len(groups) <= 12 else 2)
figure.savefig(output_folder / "discover_z_umap.png", dpi=200, bbox_inches="tight")
