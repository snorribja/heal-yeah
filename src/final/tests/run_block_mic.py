"""Block-level MIG and MIC as defined in the DisCoVR paper (Slavutsky et al., arXiv 2506.17182v2, Appendix E).
Run from src/final/tests/.

    MIG(w;z) = (I(y;w) - I(y;z)) / H(y)             mutual information gap between the blocks
    MIC(w;z) = I(y;w) / (I(y;w) + I(y;z))           mutual information completeness (not the maximal information coefficient)

y is a label (species, tissue, cell type, phase), w and z are whole latent blocks. A clean split has species MIC near 1.
I(y;block) is estimated with k = 20 nearest neighbours, as in the paper, using the version for a discrete label
(Ross 2014), on standardised dimensions and several random draws of cells. Label values with too few cells in a draw
are left out. Writes outputs/disentanglement/block_mic.csv.
"""
import sys
sys.path.append("../modules")
import numpy as np
import pandas as pd
from scipy.special import digamma
from sklearn.neighbors import KDTree
import preprocess_data
from disentanglement_metrics import BLOCK_PAIRS, FACTORS, draw_cells, entropy

LATENT_FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "latents"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "disentanglement"
NEIGHBOURS, CELLS, DRAWS = 20, 10000, 5


def information_with_label(block, labels):
    """Mutual information (nats) between a continuous block and a discrete label (Ross 2014)."""
    block = (block - block.mean(axis=0)) / block.std(axis=0)
    values, codes, counts = np.unique(labels, return_inverse=True, return_counts=True)
    radius = np.empty(len(block))
    for code in range(len(values)):
        rows = np.flatnonzero(codes == code)
        distances, _ = KDTree(block[rows]).query(block[rows], k=NEIGHBOURS + 1)      # the first neighbour is the cell itself
        radius[rows] = distances[:, -1]
    within = KDTree(block).query_radius(block, np.nextafter(radius, 0), count_only=True)      # includes the cell itself
    value = digamma(len(block)) + digamma(NEIGHBOURS) - digamma(counts[codes]).mean() - digamma(within).mean()
    return max(float(value), 0.0)


def check():
    generator = np.random.default_rng(0)
    labels = generator.integers(0, 2, 5000)
    noise = generator.normal(size=(5000, 10))
    separated = noise + 20 * labels[:, None]
    low, high = information_with_label(noise, labels), information_with_label(separated, labels)
    print(f"check: unrelated {low:.3f} (0), fully separated {high:.3f} (log 2 = {np.log(2):.3f})", flush=True)
    assert low < 0.03 and abs(high - np.log(2)) < 0.03


def run():
    check()
    cell_names = np.load(LATENT_FOLDER / "cell_names.npy", allow_pickle=True).astype(str)
    cells = pd.read_csv(LATENT_FOLDER.parent / "umap_coordinates.csv", index_col=0, usecols=[0, 1, 2, 3, 4, 5]).loc[cell_names]
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").set_index("sample")
    cells["phase"] = [design["phase"][name.split("_")[0]] for name in cells.index]
    rows = []
    for model, (z_name, w_name) in BLOCK_PAIRS.items():
        z, w = [np.load(LATENT_FOLDER / f"{name}.npy").astype(np.float64) for name in (z_name, w_name)]
        for draw in range(DRAWS):
            chosen = draw_cells(CELLS, len(z), seed=draw)
            for factor in FACTORS:
                labels = cells[factor].astype(str).to_numpy()[chosen]
                sizes = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy()
                kept = sizes > 2 * NEIGHBOURS
                in_z = information_with_label(z[chosen][kept], labels[kept])
                in_w = information_with_label(w[chosen][kept], labels[kept])
                label_entropy = entropy(labels[kept])
                rows.append(dict(model=model, factor=factor, draw=draw, information_z=in_z, information_w=in_w,
                                 entropy=label_entropy, mig=(in_w - in_z) / label_entropy, mic=in_w / (in_w + in_z),
                                 cells=int(kept.sum())))
        print(model, "done", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_FOLDER / "block_mic.csv", index=False)
    print(result.groupby(["model", "factor"], sort=False)[["information_z", "information_w", "entropy", "mig", "mic"]]
          .agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    run()
