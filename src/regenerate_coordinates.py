from pathlib import Path
import gzip
import sys
import tarfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
WORK = DATA / "final_report" / "full_cohort"
TITLES = ROOT / "src/poster_figures/sample_titles.csv"
SEED = 0
sys.path.insert(0, str(Path(__file__).resolve().parent / "poster_modules"))
import build_datasets
import discover
import match_genes
import pca
import scGen

WORK.mkdir(parents=True, exist_ok=True)
titles = pd.read_csv(TITLES).set_index("sample")
inputs = Path(__file__).resolve().parent / "inputs"
cells = pd.read_csv(inputs / "cells.csv", index_col=0)
assert cells["sample"].map(titles["study"]).eq(cells["study"]).all()
assert cells["injured"].notna().all()
assert cells.index.is_unique and len(cells) == 128824 and cells["sample"].nunique() == 43

species = cells.groupby("study")["species"].first()
genes = {}
for study in species.index:
    path = inputs / f"{study}_genes.csv"
    genes[study] = set(pd.read_csv(path, usecols=[0], keep_default_na=False).iloc[:, 0])
fish = set.union(*(genes[s] for s in species.index if species[s] == "zebrafish"))
mouse = set.union(*(genes[s] for s in species.index if species[s] == "mouse"))
pairs = match_genes.make_gene_table(sorted(fish), sorted(mouse))
matched = pairs[pairs["match_type"].isin(["one_to_one", "copies_combined"])]
common = set(matched.mouse_gene)
for study, gene_names in genes.items():
    if species[study] == "mouse":
        common &= gene_names
    else:
        common &= set(matched.loc[matched.zebrafish_gene.isin(gene_names), "mouse_gene"])
common = sorted(common)
print(f"{len(common)} shared genes before variable-gene selection", flush=True)

def read_heart(info):
    titles = {"GSM4340637": "wt_unjuried_1", "GSM4340638": "wt_unjuried_2",
              "GSM4340639": "wt_2dpi_1", "GSM4340640": "wt_2dpi_2",
              "GSM4340641": "wt_7dpi_1", "GSM4340642": "wt_7dpi_2", "GSM4340643": "wt_14dpi"}
    path = DATA / "GSE145980/GSE145980_zebrafish_nonCM_wildtype_scRNA_raw_count_matrix.csv"
    names = [titles[k] + "_" + cell.split("_", 1)[1] for cell, k in zip(info.index, info["sample"])]
    first = pd.read_csv(path, nrows=0).columns[0]
    blocks, symbols = [], []
    for block in pd.read_csv(path, usecols=[first, *names], index_col=0, chunksize=256):
        blocks.append(sparse.csr_matrix(block[names].to_numpy(dtype=np.float32)))
        symbols.extend(block.index)
    result = ad.AnnData(sparse.vstack(blocks).T.tocsr(), obs=info.copy(), var=pd.DataFrame(index=symbols))
    result.var_names_make_unique()
    return result

def read_library(study, sample, cell_ids):
    folder = DATA / study
    if study == "GSE137971":
        archive = WORK.parent / "GSE137971_RAW.tar"
        with tarfile.open(archive) as tar:
            member, = [m for m in tar if m.name.startswith(sample + "_") and m.name.endswith(".csv.gz")]
            barcodes = {cell.split("_", 1)[1] for cell in cell_ids}
            rows, names = [], []
            with gzip.open(tar.extractfile(member), "rt") as counts_file:
                genes = counts_file.readline().strip().split(",")[1:]
                for line in counts_file:
                    barcode, counts = line.split(",", 1)
                    if barcode in barcodes:
                        values = np.fromstring(counts, sep=",", dtype=np.float32)
                        assert len(values) == len(genes)
                        rows.append(sparse.csr_matrix(values.reshape(1, -1)))
                        names.append(barcode)
        table = pd.read_csv(DATA / "GSE306419/GSM9199072_SID169367_features.tsv",
                            sep="\t", header=None, usecols=[0, 1], dtype=str)
        symbols = dict(zip(table[0], table[1]))
        index = pd.Index([symbols.get(g, g) for g in genes])
        result = ad.AnnData(sparse.vstack(rows), obs=pd.DataFrame(index=names), var=pd.DataFrame(index=index))
        result.var_names_make_unique()
        return result
    if study == "GSE155678":
        return build_datasets.read_10x_h5(list(folder.glob(sample + "_*.h5")))
    if study == "GSE135985":
        library_folder, = folder.glob(sample + "_*")
        return build_datasets.read_mtx([f for f in library_folder.rglob("*") if f.is_file()])
    return build_datasets.read_mtx(list(folder.glob(sample + "_*")))

prepared = WORK / "figure6_input.h5ad"
if not prepared.exists():
    studies = []
    for study, info in cells.groupby("study", sort=False):
        print("Reading", study, flush=True)
        if study == "GSE145980":
            raw = read_heart(info)
        else:
            parts = []
            for sample, sample_info in info.groupby("sample", sort=False):
                raw = read_library(study, sample, sample_info.index)
                raw.obs_names = sample + "_" + raw.obs_names
                parts.append(raw[sample_info.index].copy())
            raw = ad.concat(parts, join="outer", fill_value=0)[info.index].copy()
        if study == "GSE137971":
            assert set(raw.var_names) == genes[study], "Fin gene-symbol mapping differs from the team reference"
        raw.layers["counts"] = raw.X
        if species[study] == "zebrafish":
            counts = match_genes.to_mouse_genes(raw, pairs, common)
        else:
            present = pd.Index(common).get_indexer(raw.var_names)
            keep = present >= 0
            project = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.float32),
                                         (np.flatnonzero(keep), present[keep])), shape=(raw.n_vars, len(common)))
            counts = raw.X @ project
        raw.obs = info.copy()
        studies.append(match_genes.make_matched_study(raw, counts, pd.DataFrame(index=common)))
    joint = ad.concat(studies, join="inner", merge="first")
    joint.obs_names_make_unique()
    genes = sc.pp.highly_variable_genes(joint, n_top_genes=2000, batch_key="study", inplace=False)
    joint = joint[:, genes["highly_variable"].values].copy()
    assert joint.obs_names.equals(cells.index) and joint.n_vars == 2000
    joint.write_h5ad(WORK / "figure6_input.partial.h5ad")
    (WORK / "figure6_input.partial.h5ad").replace(prepared)
else:
    joint = ad.read_h5ad(prepared)
assert joint.obs_names.equals(cells.index) and joint.n_vars == 2000

coordinates = {}
for name, model in [("PCA", pca.PCA(50)), ("scGen", scGen.ScGen()), ("Discover", discover.Discover())]:
    path = WORK / f"figure6_{name}.npz"
    if not path.exists():
        print("Fitting", name, flush=True)
        model.fit(joint, seed=SEED)
        values = model.embed(joint)
        if name != "PCA":
            model_path = WORK / f"poster_{name}.pt"
            torch.save(model, model_path.with_suffix(".partial.pt"))
            model_path.with_suffix(".partial.pt").replace(model_path)
        np.savez_compressed(WORK / "figure6_model.partial.npz", cell_id=joint.obs_names.to_numpy(dtype=str), values=values)
        (WORK / "figure6_model.partial.npz").replace(path)
    with np.load(path) as saved:
        assert np.array_equal(saved["cell_id"], cells.index)
        coordinates[name] = saved["values"]
    assert coordinates[name].shape == (len(cells), {"PCA": 50, "scGen": 100, "Discover": 10}[name])
    assert np.isfinite(coordinates[name]).all()
np.savez_compressed(WORK / "figure6_latents.partial.npz", cell_id=cells.index.to_numpy(dtype=str),
                    PCA=coordinates["PCA"], scGen=coordinates["scGen"], Discover=coordinates["Discover"])
(WORK / "figure6_latents.partial.npz").replace(WORK / "figure6_latents.npz")
