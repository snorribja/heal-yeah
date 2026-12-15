"""DRAFT step 5: the injury response in three latent spaces (scGen, Discover, PCA).

Not part of run_pipeline.ipynb yet; used by run_pipeline_draft.ipynb. Results go to outputs/draft/injury_response/.

Every study is read from data/matched/ (both species on the same mouse genes) with its cell types from
outputs/cell_types/. The same number of cells is drawn from every sample. Then:
    scGen     one model per species (as in Milestone 2)
    Discover  one model for both species (its shared space z)
    PCA       one model per species (the simple baseline)
For each model: the latent-shift example, activation A per study, outcome, phase and cell type, and mouse
regenerating vs scarring (Figures 3-5 of Milestone 2). For Discover also: does the zebrafish injury shift point the
same way as the mouse regenerating or the mouse scarring shift?

Usage:
    import injury_response
    result = injury_response.run()
"""
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt

import preprocess_data
import match_genes
import label_cell_types
import scCODA
import scGen
import discover
import pca

# ---------------- settings ----------------
MAX_CELLS_PER_SAMPLE = 1000        # None = every cell (no subsampling)
NUMBER_OF_GENES = 2000
PCA_COMPONENTS = 50
SEED = 0
EXAMPLE = ("GSE135985", "regenerating", "fibroblast")      # study, outcome, cell type for the latent-shift figure
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "draft" / "injury_response"
MODELS = ["scGen", "Discover", "PCA"]


# ---------------- data ----------------
def draw_cells(adata, max_cells_per_sample, seed=SEED):
    """The same number of cells from every sample (at most max_cells_per_sample); None keeps every cell."""
    if max_cells_per_sample is None:
        return adata
    random = np.random.default_rng(seed)
    keep = []
    for sample, rows in adata.obs.groupby("sample", observed=True).indices.items():
        keep.extend(random.choice(rows, size=min(len(rows), max_cells_per_sample), replace=False))
    return adata[np.sort(keep)].copy()


def load_cells(accessions=preprocess_data.ACCESSIONS):
    """Both species on matched genes, with cell types, cut to the most variable genes."""
    studies = []
    for accession in accessions:
        adata = draw_cells(match_genes.load(accession), MAX_CELLS_PER_SAMPLE)
        labels = label_cell_types.load(accession)
        adata.obs["cell_type"] = labels.loc[adata.obs_names, "cell_type"].values
        studies.append(adata)
        print(f"{accession}: {adata.n_obs} cells")
    combined = ad.concat(studies, join="inner", merge="first")
    combined.obs_names_make_unique()
    genes = sc.pp.highly_variable_genes(combined, n_top_genes=NUMBER_OF_GENES, batch_key="study", inplace=False)
    combined = combined[:, genes["highly_variable"].values].copy()
    print("both species:", combined.shape)
    return combined


def split_species(adata):
    return {species: adata[(adata.obs["species"] == species).to_numpy()].copy() for species in ["zebrafish", "mouse"]}


# ---------------- models ----------------
def fit_models(adata, seed=SEED):
    by_species = split_species(adata)
    models = {"scGen": {}, "PCA": {}}
    for species, species_adata in by_species.items():
        print(f"scGen, {species}")
        models["scGen"][species] = scGen.ScGen().fit(species_adata, seed=seed)
        models["PCA"][species] = pca.PCA(PCA_COMPONENTS).fit(species_adata)
    print("Discover, both species")
    models["Discover"] = discover.Discover().fit(adata, seed=seed)
    return models


def embed(models, adata):
    """Latent position of every cell for every model. scGen and PCA latents of the two species are different spaces;
    they are only compared within a study."""
    latents = {"Discover": models["Discover"].embed(adata)}
    for model_name in ["scGen", "PCA"]:
        parts = {species: models[model_name][species].embed(species_adata)
                 for species, species_adata in split_species(adata).items()}
        size = parts["mouse"].shape[1]
        latent = np.zeros((adata.n_obs, size))
        for species, part in parts.items():
            latent[(adata.obs["species"] == species).to_numpy()] = part
        latents[model_name] = latent
    return latents


# ---------------- Discover only: zebrafish vs mouse shift direction ----------------
def average_direction(rows):
    """Average injury shift of several studies/phases, each divided by its uninjured cell SD."""
    return np.mean([shift / spread for shift, spread in zip(rows["shift"], rows["spread"])], axis=0)


def cosine(first, second):
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


def zebrafish_vs_mouse_direction(activations):
    rows = []
    for cell_type, group in activations.groupby("cell_type"):
        zebrafish = group[group["species"] == "zebrafish"]
        regenerating = group[(group["species"] == "mouse") & (group["outcome"] == "regenerating")]
        scarring = group[(group["species"] == "mouse") & (group["outcome"] == "scarring")]
        if len(zebrafish) == 0 or len(regenerating) == 0 or len(scarring) == 0:
            continue
        direction = average_direction(zebrafish)
        rows.append(dict(cell_type=cell_type,
                         cosine_with_mouse_regenerating=cosine(direction, average_direction(regenerating)),
                         cosine_with_mouse_scarring=cosine(direction, average_direction(scarring))))
    return pd.DataFrame(rows)


def plot_direction(directions, file_path, model_name="DisCoVR z"):
    # narrow and tall (for the poster): legend under the plot, long title on two lines
    figure, axis = plt.subplots(figsize=(0.7 * len(directions) + 1.5, 5))
    x = np.arange(len(directions))
    axis.bar(x - 0.2, directions["cosine_with_mouse_regenerating"], width=0.4, color="#2f6fbf", label="mouse regenerating")
    axis.bar(x + 0.2, directions["cosine_with_mouse_scarring"], width=0.4, color="#c8632b", label="mouse scarring")
    axis.axhline(0, color="black", linewidth=0.6)
    cell_type_labels = [cell_type.replace("_", " ") for cell_type in directions["cell_type"]]
    axis.set_xticks(x, cell_type_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
    axis.set_ylabel("cosine similarity of injury shifts in z")
    axis.set_title(f"{model_name}: zebrafish injury shift vs\nmouse regenerating and scarring shifts",
                   loc="left", fontweight="bold", fontsize=9)
    figure.tight_layout()
    figure.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9,
                  title="zebrafish shift vs", title_fontsize=9)
    scGen.save_figure(figure, file_path)
    return figure


# ---------------- run ----------------
def run(accessions=preprocess_data.ACCESSIONS, seed=SEED):
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    adata = load_cells(accessions)
    models = fit_models(adata, seed)
    latents = embed(models, adata)
    activations, comparisons = {}, {}
    study, outcome, cell_type = EXAMPLE
    for model_name in MODELS:
        folder = OUTPUT_FOLDER / model_name
        latent = latents[model_name]
        species_of_example = adata.obs.loc[adata.obs["study"] == study, "species"].iloc[0]
        in_species = (adata.obs["species"] == species_of_example).to_numpy()
        scGen.plot_latent_shift(latent[in_species], adata.obs[in_species], cell_type, study, outcome,
                                title=f"{model_name}: {study}, {outcome}, {cell_type}",
                                file_path=folder / "figures" / f"latent_shift_{study}_{outcome}_{cell_type}.png")
        plt.close("all")
        activations[model_name] = scGen.activation_table(latent, adata.obs)
        comparisons[model_name] = scGen.regenerating_vs_scarring(activations[model_name])
        activations[model_name].drop(columns=["shift", "spread"]).to_csv(folder / "activation.csv", index=False)
        comparisons[model_name].to_csv(folder / "regenerating_vs_scarring.csv", index=False)
        scGen.plot_activation(activations[model_name], scCODA.ARM_NAMES, folder / "figures" / "activation.png",
                              title=f"{model_name}: activation after injury, per study, outcome and phase")
        scGen.plot_regenerating_vs_scarring(comparisons[model_name], folder / "figures" / "regenerating_vs_scarring.png",
                                            title=f"{model_name}, mouse: regenerating vs scarring (number = activation of the difference)")
        plt.close("all")
    directions = zebrafish_vs_mouse_direction(activations["Discover"])
    directions.to_csv(OUTPUT_FOLDER / "Discover" / "zebrafish_vs_mouse_direction.csv", index=False)
    plot_direction(directions, OUTPUT_FOLDER / "Discover" / "figures" / "zebrafish_vs_mouse_direction.png")
    plt.close("all")
    print("Saved to", OUTPUT_FOLDER)
    return dict(adata=adata, models=models, latents=latents, activations=activations, comparisons=comparisons,
                directions=directions)
