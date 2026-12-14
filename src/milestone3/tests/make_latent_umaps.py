"""UMAP of the latent space of PCA, scGen and Discover when each is fitted on both species together (report figure).
Same data and settings as test_compare_models.ipynb (seed 0, 500 cells per sample, 2000 genes), so the species
accuracy in each title is the one in outputs/model_comparison/latent_checks.csv.
Run from src/milestone3/tests/ (takes a while: it fits scGen and Discover);
"python make_latent_umaps.py --replot" redraws from the saved coordinates without refitting.
Writes outputs/report_figures/latent_umaps.png and latent_umaps.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc

sys.path.append("../modules")
import preprocess_data
import test_data
import pca
import scGen
import discover

SEED = 0
MAX_CELLS_PER_SAMPLE = 500
NUMBER_OF_GENES = 2000
PCA_COMPONENTS = 50
MODELS = ["PCA", "scGen", "Discover"]
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
COORDINATE_FILE = FIGURE_FOLDER / "latent_umaps.csv"

if "--replot" in sys.argv:
    coordinates = pd.read_csv(COORDINATE_FILE, index_col=0)
else:
    studies = test_data.load_studies(preprocess_data.ACCESSIONS, MAX_CELLS_PER_SAMPLE, SEED)
    both_species = test_data.both_species(studies, NUMBER_OF_GENES)
    latents = {"PCA": pca.PCA(PCA_COMPONENTS).fit(both_species).embed(both_species),
               "scGen": scGen.ScGen().fit(both_species, seed=SEED).embed(both_species),
               "Discover": discover.Discover().fit(both_species, seed=SEED).embed(both_species)}
    coordinates = both_species.obs[["species", "study", "cell_type", "injured"]].copy()
    for model_name, latent in latents.items():
        both_species.obsm["latent"] = latent
        sc.pp.neighbors(both_species, use_rep="latent", transformer="sklearn", random_state=SEED)
        sc.tl.umap(both_species, random_state=SEED)
        coordinates[f"{model_name}_umap_1"] = both_species.obsm["X_umap"][:, 0]
        coordinates[f"{model_name}_umap_2"] = both_species.obsm["X_umap"][:, 1]
        print(model_name, "done")
    coordinates.to_csv(COORDINATE_FILE)
print("cells:", len(coordinates))

checks = pd.read_csv(preprocess_data.RESULTS_FOLDER / "model_comparison" / "latent_checks.csv")
species_accuracy = checks[checks["seed"] == SEED].set_index("model")["species_accuracy"]

# species-specific clusters and unassigned cells go into one gray "other"
OTHER = "other"
cell_type = coordinates["cell_type"].astype(str)
coordinates["cell_type_plot"] = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
DISTINCT_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990",
                   "#9a6324", "#800000", "#808000", "#000075", "#ffe119", "#fabed4", "#aaffc3", "#dcbeff",
                   "#bfef45", "#ffd8b1"]
named_types = sorted(group for group in coordinates["cell_type_plot"].unique() if group != OTHER)
type_colors = dict(zip(named_types, DISTINCT_COLORS))
type_colors[OTHER] = "#cccccc"
species_colors = {"mouse": "#7a4fa3", "zebrafish": "#2a9d55"}
order = np.random.default_rng(SEED).permutation(len(coordinates))     # mix the points so no group is hidden
shuffled = coordinates.iloc[order]

# narrow layout (for the poster): no legends on the right; both legends sit under the grid instead
figure, axes = plt.subplots(2, 3, figsize=(8.6, 5.7), gridspec_kw=dict(wspace=0.05, hspace=0.12))
for column, model_name in enumerate(MODELS):
    for row, (color_column, colors) in enumerate([("species", species_colors), ("cell_type_plot", type_colors)]):
        axis = axes[row, column]
        for group, color in sorted(colors.items(), key=lambda pair: pair[0] != OTHER):   # gray "other" underneath
            cells = shuffled[shuffled[color_column].astype(str) == group]
            axis.scatter(cells[f"{model_name}_umap_1"], cells[f"{model_name}_umap_2"], s=1.5, color=color, alpha=0.8,
                         linewidth=0, label=group.replace("_", " "), rasterized=True)
        axis.set_xticks([])
        axis.set_yticks([])
        if row == 0:
            axis.set_title(f"{model_name}\nspecies accuracy {species_accuracy[model_name]:.2f}", fontsize=10)
        if column == 0:
            axis.set_ylabel("colored by species" if row == 0 else "colored by cell type", fontsize=10)

# legends under the grid: species on the left, cell type (4 columns) on the right
species_handles, species_labels = axes[0, 0].get_legend_handles_labels()
type_handles, type_labels = axes[1, 0].get_legend_handles_labels()
figure.legend(species_handles, species_labels, loc="upper left", bbox_to_anchor=(0.10, 0.08),
              frameon=False, markerscale=6, fontsize=8, title="species", title_fontsize=9)
figure.legend(type_handles, type_labels, loc="upper left", bbox_to_anchor=(0.25, 0.08), frameon=False,
              markerscale=6, fontsize=8, ncol=4, columnspacing=0.8, handletextpad=0.2, title="cell type", title_fontsize=9)
figure.savefig(FIGURE_FOLDER / "latent_umaps.png", dpi=600, bbox_inches="tight")
