"""Numbers for our version of Figure 6 of the DisCoVR paper (arXiv 2506.17182v3), from the saved final models (no refitting).
    expression_umap.csv   UMAP of the log-normalised expression of every cell (2,000 genes, first 50 principal components)
    gene_moments.csv      per gene: mean and variance over all cells of the observed log-normalised expression, and of
                          DisCoVR's reconstruction from z alone and from z and w, two ways:
                            decoded   the decoder's expected expression
                            sampled   counts drawn from the model's negative binomial at each cell's own total, then
                                      log-normalised like the data, so count noise is in both
                          and observed_between, the variance between the two species means
Run from src/final/tests/. Writes to outputs/discovr_figure6/."""
import sys
sys.path.append("../modules")
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.decomposition import TruncatedSVD
import preprocess_data
import test_data
import discover
from refit_gene_program_models import SEED, NUMBER_OF_GENES, REFIT_FOLDER, REFIT_LATENT_FOLDER

OUTPUT = preprocess_data.RESULTS_FOLDER / "discovr_figure6"
OUTPUT.mkdir(exist_ok=True)
adata = test_data.both_species(test_data.load_studies(preprocess_data.ACCESSIONS, 10**9, SEED), NUMBER_OF_GENES)
assert (np.load(REFIT_LATENT_FOLDER / "cell_names.npy", allow_pickle=True) == adata.obs_names.to_numpy()).all()
model = discover.Discover.load(REFIT_FOLDER / "DisCoVR.pt")
assert list(adata.var_names) == list(model.genes)
z, w = [np.load(REFIT_LATENT_FOLDER / f"DisCoVR {part}.npy") for part in "zw"]
counts = sparse.csr_matrix(adata.layers["counts"], dtype=np.float32)
totals = np.maximum(np.asarray(counts.sum(axis=1)), 1.0)
zebrafish = (adata.obs["species"].astype(str) == "zebrafish").to_numpy()
inverse_dispersion = np.exp(model.network.log_inverse_dispersion.detach().cpu().numpy()).astype(float)
random = np.random.default_rng(SEED)


def normalise(values):
    return np.log1p(values / np.maximum(values.sum(axis=1, keepdims=True), 1.0) * 1e4)


sources = ["observed", "decoded_z", "decoded_zw", "sampled_z", "sampled_zw"]
sums = {source: np.zeros((2, 3, NUMBER_OF_GENES)) for source in sources}       # species x (cells, sum, sum of squares)
for start in range(0, len(z), 4096):
    rows = slice(start, start + 4096)
    values = {"observed": normalise(counts[rows].toarray().astype(float))}
    for name, latent in [("z", (z[rows],)), ("zw", (z[rows], w[rows]))]:
        proportions = model.decode(*latent).astype(float)
        values[f"decoded_{name}"] = np.log1p(proportions * 1e4)
        mean = proportions * totals[rows]
        values[f"sampled_{name}"] = normalise(random.poisson(random.gamma(inverse_dispersion, mean / inverse_dispersion)).astype(float))
    for source, matrix in values.items():
        for number, chosen in enumerate([~zebrafish[rows], zebrafish[rows]]):
            sums[source][number] += [np.full(NUMBER_OF_GENES, chosen.sum()), matrix[chosen].sum(axis=0), (matrix[chosen] ** 2).sum(axis=0)]
table = pd.DataFrame(index=adata.var_names)
for source, (mouse, fish) in sums.items():
    number, total, squares = mouse + fish
    table[f"{source}_mean"] = total / number
    table[f"{source}_variance"] = squares / number - (total / number) ** 2
    overall, parts = total / number, [mouse, fish]
    table[f"{source}_between"] = sum(part[0] / number * (part[1] / part[0] - overall) ** 2 for part in parts)
table.to_csv(OUTPUT / "gene_moments.csv", index_label="gene")
print(table.describe().round(3).T.to_string(), flush=True)

import umap
log_values = counts.multiply(1e4 / totals).tocsr()
log_values.data = np.log1p(log_values.data)
components = TruncatedSVD(50, random_state=SEED).fit_transform(log_values)
points = umap.UMAP(random_state=SEED).fit_transform(components)
pd.DataFrame(points, index=adata.obs_names, columns=["umap_1", "umap_2"]).to_csv(OUTPUT / "expression_umap.csv")
print("done", flush=True)
