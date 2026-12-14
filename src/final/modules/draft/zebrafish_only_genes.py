"""DRAFT step 7 (question 3): zebrafish genes with no mouse match that respond to injury.

Not part of run_pipeline.ipynb yet; used by run_pipeline_draft.ipynb. Results go to outputs/draft/zebrafish_only_genes/.

These genes cannot be compared with mouse, so they are tested within zebrafish only. For each zebrafish study and
each cell type (and all cells together), the change of a gene is the average injured sample minus the average
uninjured sample (log-normalised expression, from data/preprocessed/). A gene responds in a study when it is
expressed (average at least MIN_EXPRESSION in injured or uninjured samples) and changes by at least MIN_CHANGE.
A gene is a candidate when it responds in the same direction in at least MIN_STUDIES of the zebrafish studies
(heart, fin and skin), i.e. in more than one tissue.

Usage:
    import zebrafish_only_genes
    candidates = zebrafish_only_genes.run()
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import preprocess_data
import match_genes
import label_cell_types
import scGen

# ---------------- settings ----------------
MIN_EXPRESSION = 0.1
MIN_CHANGE = 0.5            # log-normalised units (about 1.6-fold for well-expressed genes)
MIN_STUDIES = 2
MIN_CELLS = 20              # a cell type needs this many cells in a sample to be used in that sample
CELL_TYPES = ["all cells", "fibroblast", "macrophage", "endothelial", "basal_keratinocyte"]
TOP_GENES = 30
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "draft" / "zebrafish_only_genes"


def zebrafish_studies():
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv")
    in_use = design[design["accession"].isin(preprocess_data.ACCESSIONS)]
    return sorted(in_use.loc[in_use["species"] == "zebrafish", "accession"].unique())


def sample_means(adata, genes):
    """Average expression of genes in every sample (cells x genes -> samples x genes)."""
    values = adata[:, genes].X
    values = values.toarray() if hasattr(values, "toarray") else np.asarray(values)
    return pd.DataFrame(values, columns=genes).groupby(adata.obs["sample"].to_numpy()).mean()


def study_changes(accession, only_genes):
    adata = preprocess_data.load(accession)
    labels = label_cell_types.load(accession)
    adata.obs["cell_type"] = labels.loc[adata.obs_names, "cell_type"].values
    genes = [gene for gene in only_genes if gene in set(adata.var_names)]
    rows = []
    for cell_type in CELL_TYPES:
        cells = adata if cell_type == "all cells" else adata[(adata.obs["cell_type"] == cell_type).to_numpy()]
        sizes = cells.obs["sample"].value_counts()
        cells = cells[cells.obs["sample"].isin(sizes.index[sizes >= MIN_CELLS]).to_numpy()]
        injured = cells.obs["injured"].astype(bool).to_numpy()
        if injured.sum() == 0 or (~injured).sum() == 0:
            continue
        injured_means = sample_means(cells[injured], genes)
        uninjured_means = sample_means(cells[~injured], genes)
        table = pd.DataFrame(dict(zebrafish_gene=genes, accession=accession,
                                  tissue=adata.obs["tissue"].iloc[0], cell_type=cell_type,
                                  injured_mean=injured_means.mean().to_numpy(),
                                  uninjured_mean=uninjured_means.mean().to_numpy(),
                                  n_injured_samples=len(injured_means), n_uninjured_samples=len(uninjured_means)))
        table["change"] = table["injured_mean"] - table["uninjured_mean"]
        table["responds"] = ((table[["injured_mean", "uninjured_mean"]].max(axis=1) >= MIN_EXPRESSION)
                             & (table["change"].abs() >= MIN_CHANGE))
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def candidates_from(changes):
    responding = changes[changes["responds"]].copy()
    responding["direction"] = np.where(responding["change"] > 0, "up", "down")
    counted = (responding.groupby(["cell_type", "zebrafish_gene", "direction"])
               .agg(n_studies=("accession", "nunique"), tissues=("tissue", lambda values: ", ".join(sorted(set(values)))),
                    average_change=("change", "mean"))
               .reset_index())
    return counted[counted["n_studies"] >= MIN_STUDIES].sort_values(["cell_type", "n_studies", "average_change"],
                                                                    ascending=[True, False, False])


def plot_top(changes, candidates, file_path):
    chosen = candidates[candidates["cell_type"] == "all cells"]
    chosen = chosen.reindex(chosen["average_change"].abs().sort_values(ascending=False).index).head(TOP_GENES)
    if len(chosen) == 0:
        return None
    table = (changes[(changes["cell_type"] == "all cells") & changes["zebrafish_gene"].isin(chosen["zebrafish_gene"])]
             .pivot_table(index="zebrafish_gene", columns="tissue", values="change").reindex(chosen["zebrafish_gene"]))
    limit = np.nanpercentile(np.abs(table.to_numpy()), 98)
    figure, axis = plt.subplots(figsize=(0.9 * table.shape[1] + 4, 0.3 * len(table) + 2))
    image = axis.imshow(table.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(table.shape[1]), table.columns, fontsize=8)
    axis.set_yticks(range(len(table)), table.index, fontsize=7.5)
    figure.colorbar(image, ax=axis, fraction=0.08, pad=0.04, label="injured - uninjured (log expression)")
    axis.set_title("Zebrafish-only genes that respond\nto injury in 2 or more tissues (all cells)", loc="left",
                   fontweight="bold", fontsize=9)
    scGen.save_figure(figure, file_path)
    return figure


def run():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    only_table = pd.read_csv(match_genes.OUTPUT_FOLDER / "zebrafish_only_genes.csv")
    only_genes = only_table["zebrafish_gene"].dropna().unique().tolist()
    studies = zebrafish_studies()
    print(f"{len(only_genes)} zebrafish genes with no single mouse match; studies: {studies}")
    changes = pd.concat([study_changes(accession, only_genes) for accession in studies], ignore_index=True)
    changes.to_csv(OUTPUT_FOLDER / "changes_per_study.csv", index=False)
    candidates = candidates_from(changes)
    # ambiguous genes match several mouse genes, so they are flagged rather than called zebrafish-only
    candidates = candidates.merge(only_table[["zebrafish_gene", "match_type"]].drop_duplicates(),
                                  on="zebrafish_gene", how="left")
    candidates.to_csv(OUTPUT_FOLDER / "candidates.csv", index=False)
    print(candidates.groupby("cell_type").size().rename("candidate genes").to_string())
    plot_top(changes, candidates, OUTPUT_FOLDER / "figures" / "top_candidates.png")
    plt.close("all")
    print("Saved to", OUTPUT_FOLDER)
    return dict(changes=changes, candidates=candidates)
