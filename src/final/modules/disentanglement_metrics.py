"""Standard disentanglement metrics (MIG and DCI) for the final latent spaces, plus a block-level z/w version.

Factors are the known labels of each cell: species, tissue, cell type and injury phase.

MIG, mutual information gap (Chen et al. 2018)
    For each factor, the mutual information between the factor and every latent dimension (each dimension cut into
    NUMBER_OF_BINS equal-count bins). MIG = (largest MI - second largest MI) / entropy of the factor.
    1 = one dimension holds the factor alone; 0 = the factor is spread over several dimensions.

DCI, disentanglement / completeness / informativeness (Eastwood and Williams 2018)
    A logistic regression predicts each factor from the standardised latent dimensions. The importance of a dimension
    for a factor is its mean absolute coefficient. From the dimensions x factors importance matrix:
        disentanglement  does each dimension serve one factor only? (1 - entropy over factors, weighted by importance)
        completeness     is each factor held by few dimensions? (1 - entropy over dimensions)
        informativeness  balanced accuracy on held-out samples (train and test split by sample)

Block level (z/w models only)
    The same logistic regression on z and w side by side. Share of each factor's importance that sits in w.
    For a clean split, species should sit in w (share near 1) and cell type in z (share near 0).

    import disentanglement_metrics
    results = disentanglement_metrics.run(latents, cells)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mutual_info_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

FACTORS = ["species", "tissue", "cell_type", "phase"]
NUMBER_OF_BINS = 20
CELLS_FOR_DCI = 30000          # cells drawn for the logistic regressions (all cells are used for MIG)
TEST_FRACTION = 0.25
SEED = 0
BLOCK_PAIRS = {"DisCoVR": ("DisCoVR z", "DisCoVR w"), "conformal AE": ("conformal AE z", "conformal AE w")}


# ---------------- MIG ----------------
def bin_dimension(values, number_of_bins=NUMBER_OF_BINS):
    edges = np.quantile(values, np.linspace(0, 1, number_of_bins + 1)[1:-1])
    return np.searchsorted(edges, values)


def entropy(labels):
    counts = pd.Series(labels).value_counts().to_numpy()
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log(probabilities)).sum())


def mutual_information_gap(latent, cells, factors=FACTORS):
    binned = [bin_dimension(latent[:, dimension]) for dimension in range(latent.shape[1])]
    rows = []
    for factor in factors:
        labels = cells[factor].astype(str).to_numpy()
        information = np.sort([mutual_info_score(labels, column) for column in binned])[::-1]
        rows.append(dict(factor=factor, mig=(information[0] - information[1]) / entropy(labels),
                         best_dimension_information=information[0] / entropy(labels)))
    return pd.DataFrame(rows)


# ---------------- DCI ----------------
def fit_factor(latent, labels, groups, seed=SEED):
    """Logistic regression from the latent to one factor, train/test split by sample. Returns importance and accuracy."""
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=seed)
    train, test = next(split.split(latent, labels, groups))
    scaler = StandardScaler().fit(latent[train])
    model = LogisticRegression(max_iter=2000)
    model.fit(scaler.transform(latent[train]), labels[train])
    importance = np.abs(model.coef_).mean(axis=0)
    accuracy = balanced_accuracy_score(labels[test], model.predict(scaler.transform(latent[test])))
    return importance, accuracy


def importance_matrix(latent, cells, factors=FACTORS):
    groups = cells["sample"].to_numpy()
    columns, accuracies = [], {}
    for factor in factors:
        importance, accuracy = fit_factor(latent, cells[factor].astype(str).to_numpy(), groups)
        columns.append(importance)
        accuracies[factor] = accuracy
    return np.column_stack(columns), accuracies


def normalised_entropy(probabilities, base):
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(base))


def dci_scores(importance, accuracies, factors=FACTORS):
    """importance: dimensions x factors. Returns one row per factor plus an overall row."""
    dimension_totals = importance.sum(axis=1)
    per_dimension = np.array([1 - normalised_entropy(row / row.sum(), len(factors)) if row.sum() > 0 else 0
                              for row in importance])
    disentanglement = float((per_dimension * dimension_totals / dimension_totals.sum()).sum())
    rows = []
    for index, factor in enumerate(factors):
        column = importance[:, index]
        completeness = 1 - normalised_entropy(column / column.sum(), importance.shape[0])
        rows.append(dict(factor=factor, completeness=completeness, informativeness=accuracies[factor]))
    table = pd.DataFrame(rows)
    table["disentanglement"] = disentanglement
    return table


# ---------------- block level (z and w) ----------------
def block_shares(z, w, cells, factors=FACTORS):
    """Share of each factor's importance that sits in w, from one regression on z and w side by side."""
    importance, accuracies = importance_matrix(np.hstack([z, w]), cells, factors)
    in_w = importance[z.shape[1]:].sum(axis=0) / importance.sum(axis=0)
    return pd.DataFrame(dict(factor=factors, share_in_w=in_w,
                             informativeness_z_and_w=[accuracies[factor] for factor in factors]))


# ---------------- all models ----------------
def draw_cells(number_of_cells, total, seed=SEED):
    generator = np.random.default_rng(seed)
    return np.sort(generator.choice(total, size=min(number_of_cells, total), replace=False))


def run(latents, cells):
    """latents: model name -> array (cells x dimensions), rows in the order of cells."""
    chosen = draw_cells(CELLS_FOR_DCI, len(cells))
    chosen_cells = cells.iloc[chosen].reset_index(drop=True)
    mig_tables, dci_tables, block_tables = [], [], []
    for model_name, latent in latents.items():
        print(f"{model_name}: {latent.shape[1]} dimensions")
        mig_tables.append(mutual_information_gap(latent, cells).assign(model=model_name))
        importance, accuracies = importance_matrix(latent[chosen], chosen_cells)
        dci_tables.append(dci_scores(importance, accuracies).assign(model=model_name))
    for pair_name, (z_name, w_name) in BLOCK_PAIRS.items():
        if z_name in latents and w_name in latents:
            block_tables.append(block_shares(latents[z_name][chosen], latents[w_name][chosen], chosen_cells)
                                .assign(model=pair_name))
    return dict(mig=pd.concat(mig_tables, ignore_index=True), dci=pd.concat(dci_tables, ignore_index=True),
                block=pd.concat(block_tables, ignore_index=True))
