"""DRAFT: two checks on the held-out Huang lab tendon data (B6 neonatal = heals well, B6 adult = scars; MRL left out),
chosen before looking at their results.

1. Is the neonatal injury response really smaller than the adult one?
   Activation A (tendon.py / scGen.activation_size) per cell type, model and arm. The adult uninjured sample is tiny
   (16 fibroblasts), and a small baseline adds noise that makes A larger. So the neonatal cells are drawn down to
   exactly the adult cell numbers (uninjured and injured), many times, and A is recomputed each time. The gap is
   real if the adult A is above (nearly) all of the size-matched neonatal values.

2. Does the neonatal-vs-adult difference in tendon look like the public regenerating-vs-scarring difference, gene by gene?
   For each gene (the 2,000 genes the models use), mean log expression:
       tendon score = (neonatal injured - neonatal uninjured) - (adult injured - adult uninjured)
       public score = (regenerating injured - its uninjured) - (scarring injured - its uninjured), per mouse study
   Spearman correlation between the tendon score and the average public score, and the overlap of the top 100
   genes (hypergeometric test). For scale, the same correlation between pairs of public studies.

Nothing per cell is written to disk. Results: outputs/draft/tendon/positive_*.csv
Usage:
    import tendon_positive
    result = tendon_positive.run()
"""
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr, hypergeom

import preprocess_data
import injury_response
import tendon

MODELS = tendon.MODELS
ALL_CELLS = tendon.ALL_CELLS
CELL_TYPES = ["fibroblast", "endothelial", ALL_CELLS]   # the cell types with enough cells in all four adult/neonatal arms
DAYS = [3, 14]
REPEATS = 500
TOP_GENES = 100
SEED = 0
OUTPUT_FOLDER = tendon.OUTPUT_FOLDER


def activation(injured, uninjured):
    """Activation A: root mean square over latent dimensions of (mean shift / uninjured SD)."""
    spread = np.maximum(uninjured.std(axis=0), 1e-3)
    return float(np.sqrt(np.mean(((injured.mean(axis=0) - uninjured.mean(axis=0)) / spread) ** 2)))


def cell_mask(info, group, days, cell_type):
    chosen = (info["group"] == group).to_numpy() & (info["days"] == days).to_numpy()
    if cell_type != ALL_CELLS:
        chosen &= (info["cell_type"] == cell_type).to_numpy()
    return chosen


# ---------------- 1. activation, size matched ----------------
def activation_check(latents, info):
    random = np.random.default_rng(SEED)
    rows, draws = [], []
    for model_name in MODELS:
        latent = latents[model_name]
        for cell_type in CELL_TYPES:
            adult_uninjured = cell_mask(info, "B6 adult", 0, cell_type)
            neonatal_uninjured = np.flatnonzero(cell_mask(info, "B6 neonatal", 0, cell_type))
            for days in DAYS:
                adult_injured = cell_mask(info, "B6 adult", days, cell_type)
                neonatal_injured = np.flatnonzero(cell_mask(info, "B6 neonatal", days, cell_type))
                adult_value = activation(latent[adult_injured], latent[adult_uninjured])
                size_uninjured = min(adult_uninjured.sum(), len(neonatal_uninjured))
                size_injured = min(adult_injured.sum(), len(neonatal_injured))
                matched = np.array([activation(
                    latent[random.choice(neonatal_injured, size_injured, replace=False)],
                    latent[random.choice(neonatal_uninjured, size_uninjured, replace=False)]) for _ in range(REPEATS)])
                rows.append(dict(model=model_name, cell_type=cell_type, days=days,
                                 adult_uninjured_cells=int(adult_uninjured.sum()), adult_injured_cells=int(adult_injured.sum()),
                                 adult_activation=adult_value,
                                 neonatal_activation_all_cells=activation(latent[neonatal_injured], latent[neonatal_uninjured]),
                                 neonatal_size_matched_median=float(np.median(matched)),
                                 neonatal_size_matched_low_95=float(np.quantile(matched, 0.025)),
                                 neonatal_size_matched_high_95=float(np.quantile(matched, 0.975)),
                                 share_of_draws_below_adult=float((matched < adult_value).mean())))
                draws.append(pd.DataFrame(dict(model=model_name, cell_type=cell_type, days=days, activation=matched)))
    return pd.DataFrame(rows), pd.concat(draws, ignore_index=True)


# ---------------- 2. gene-level comparison ----------------
def mean_expression(adata, mask):
    values = adata.X[mask]
    return np.asarray(values.mean(axis=0)).ravel() if sparse.issparse(values) else values.mean(axis=0)


def public_scores(public, cell_type):
    """Per mouse study: (regenerating injured - its uninjured) - (scarring injured - its uninjured), per gene."""
    info = public.obs
    scores = {}
    for study in info.loc[info["species"] == "mouse", "study"].unique():
        same = (info["study"] == study).to_numpy()
        if cell_type != ALL_CELLS:
            same = same & (info["cell_type"] == cell_type).to_numpy()
        changes = {}
        for outcome in ["regenerating", "scarring"]:
            injured = same & info["injured"].astype(bool).to_numpy() & (info["outcome"] == outcome).to_numpy()
            groups = info.loc[injured, "group"].unique()
            uninjured = same & ~info["injured"].astype(bool).to_numpy() & info["group"].isin(groups).to_numpy()
            if injured.sum() >= 20 and uninjured.sum() >= 20:
                changes[outcome] = mean_expression(public, injured) - mean_expression(public, uninjured)
        if len(changes) == 2:
            scores[study] = changes["regenerating"] - changes["scarring"]
    return pd.DataFrame(scores, index=public.var_names)


def tendon_score(data, cell_type, days):
    info = data.obs
    change = {}
    for group in ["B6 neonatal", "B6 adult"]:
        change[group] = (mean_expression(data, cell_mask(info, group, days, cell_type))
                         - mean_expression(data, cell_mask(info, group, 0, cell_type)))
    return pd.Series(change["B6 neonatal"] - change["B6 adult"], index=data.var_names)


def top_overlap(first, second, top=TOP_GENES):
    """Genes in the top `top` of both scores, and the hypergeometric chance of at least that many."""
    shared = len(set(first.nlargest(top).index) & set(second.nlargest(top).index))
    return shared, float(hypergeom.sf(shared - 1, len(first), top, top))


def gene_check(public, data):
    rows, scores = [], []
    for cell_type in CELL_TYPES:
        public_table = public_scores(public, cell_type)
        if public_table.shape[1] == 0:
            continue
        average = public_table.mean(axis=1)
        studies = list(public_table.columns)
        between = [spearmanr(public_table[a], public_table[b])[0] for i, a in enumerate(studies) for b in studies[i + 1:]]
        for days in DAYS:
            score = tendon_score(data, cell_type, days)
            correlation, p_value = spearmanr(score, average)
            shared_up, p_up = top_overlap(score, average)
            shared_down, p_down = top_overlap(-score, -average)
            # opposite directions: if these overlap as much, the shared genes are just genes that change a lot
            shared_up_vs_down, p_up_vs_down = top_overlap(score, -average)
            shared_down_vs_up, p_down_vs_up = top_overlap(-score, average)
            scores.append(pd.DataFrame(dict(cell_type=cell_type, days=days, gene=score.index,
                                            tendon_score=score.values, public_average_score=average.values)))
            rows.append(dict(cell_type=cell_type, days=days, public_studies=len(studies), genes=len(score),
                             spearman_with_public=correlation, spearman_p_value=p_value,
                             public_study_pairs_median_spearman=float(np.median(between)) if between else np.nan,
                             top100_up_shared=shared_up, top100_up_p_value=p_up,
                             top100_down_shared=shared_down, top100_down_p_value=p_down,
                             top100_tendon_up_public_down_shared=shared_up_vs_down,
                             top100_tendon_down_public_up_shared=shared_down_vs_up,
                             expected_shared_by_chance=TOP_GENES * TOP_GENES / len(score)))
    pd.concat(scores, ignore_index=True).to_csv(OUTPUT_FOLDER / "positive_gene_scores.csv", index=False)
    return pd.DataFrame(rows)


def run_gene_check():
    """Step 3 only (gene-level means per group are saved; no per-cell data)."""
    data, _ = tendon.load_and_qc()
    tendon.label_cells(data)
    data, _ = tendon.to_matched_genes(data)
    public = injury_response.load_cells(preprocess_data.ACCESSIONS)
    gene_table = gene_check(public, data[:, public.var_names].copy())
    gene_table.to_csv(OUTPUT_FOLDER / "positive_gene_overlap.csv", index=False)
    print(gene_table.round(4).to_string(index=False))
    return gene_table


def run():
    start = time.time()
    print("1. tendon data and models")
    data, _ = tendon.load_and_qc()
    tendon.label_cells(data)
    data, _ = tendon.to_matched_genes(data)
    models = tendon.load_models()
    latents = tendon.embed_tendon(models, data)

    print("\n2. activation, neonatal size matched to adult")
    activation_table, draws = activation_check(latents, data.obs)
    activation_table.to_csv(OUTPUT_FOLDER / "positive_activation_size_matched.csv", index=False)
    draws.to_csv(OUTPUT_FOLDER / "positive_activation_draws.csv", index=False)
    print(activation_table.round(3).to_string(index=False))

    print("\n3. gene level, tendon vs public")
    public = injury_response.load_cells(preprocess_data.ACCESSIONS)
    genes = data[:, public.var_names].copy()
    gene_table = gene_check(public, genes)
    gene_table.to_csv(OUTPUT_FOLDER / "positive_gene_overlap.csv", index=False)
    print(gene_table.round(4).to_string(index=False))
    print(f"\nDone in {(time.time() - start) / 60:.0f} min.")
    return dict(activation=activation_table, draws=draws, genes=gene_table)
