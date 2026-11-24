"""Small helpers shared by the test notebooks (test_*.ipynb): load the preprocessed studies, draw the same
number of cells from every sample, attach the cell-type labels, and build the model inputs."""
import numpy as np
import scanpy as sc
import anndata as ad

import preprocess_data
import match_genes
import label_cell_types

SEED = 0


def draw_cells(adata, max_cells_per_sample, seed=SEED):
    random = np.random.default_rng(seed)
    keep = []
    for sample, rows in adata.obs.groupby("sample", observed=True).indices.items():
        keep.extend(random.choice(rows, size=min(len(rows), max_cells_per_sample), replace=False))
    return adata[np.sort(keep)].copy()


def load_studies(accessions, max_cells_per_sample, seed=SEED):
    """Each study from data/preprocessed/, with its cell types from outputs/cell_types/ (run test_label_cell_types first)."""
    studies = {}
    for accession in accessions:
        adata = draw_cells(preprocess_data.load(accession), max_cells_per_sample, seed)
        labels = label_cell_types.load(accession)
        adata.obs["cell_type"] = labels.loc[adata.obs_names, "cell_type"].values
        studies[accession] = adata
        print(f"{accession}: {adata.n_obs} cells, {adata.n_vars} genes, {adata.obs['sample'].nunique()} samples, "
              f"{adata.obs['species'].iloc[0]} {adata.obs['tissue'].iloc[0]}")
    return studies


def most_variable(adata, number_of_genes):
    genes = sc.pp.highly_variable_genes(adata, n_top_genes=number_of_genes, batch_key="study", inplace=False)
    return adata[:, genes["highly_variable"].values].copy()


def combine_studies(adatas):
    combined = ad.concat(adatas, join="inner", merge="first")
    combined.obs_names_make_unique()
    return combined


def one_species(studies, number_of_genes):
    """The studies of each species on the genes they all have, cut to the most variable genes."""
    by_species = {}
    for species in ["zebrafish", "mouse"]:
        chosen = [adata for adata in studies.values() if adata.obs["species"].iloc[0] == species]
        if chosen:
            by_species[species] = most_variable(combine_studies(chosen), number_of_genes)
            print(species, by_species[species].shape)
    return by_species


def both_species(studies, number_of_genes):
    """Both species on matched genes (data/matched/), cut to the most variable genes."""
    matched = []
    for accession, adata in studies.items():
        matched_study = match_genes.load(accession)[adata.obs_names].copy()
        matched_study.obs["cell_type"] = adata.obs["cell_type"].values
        matched.append(matched_study)
    combined = most_variable(combine_studies(matched), number_of_genes)
    print("both species (matched genes)", combined.shape)
    return combined


def held_out_samples(adata, seed=SEED):
    """One sample per study, held out for the reconstruction checks."""
    random = np.random.default_rng(seed)
    held_out = [random.choice(sorted(samples.unique()))
                for _, samples in adata.obs.groupby("study", observed=True)["sample"]]
    return adata.obs["sample"].isin(held_out).to_numpy()
