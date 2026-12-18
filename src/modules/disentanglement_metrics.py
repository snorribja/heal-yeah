import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mutual_info_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

FACTORS = ["species", "tissue", "cell_type", "phase"]
NUMBER_OF_BINS = 20
CELLS_FOR_DCI = 30000
TEST_FRACTION = 0.25
SEED = 0
BLOCK_PAIRS = {"DisCoVR": ("DisCoVR z", "DisCoVR w"), "conformal AE": ("conformal AE z", "conformal AE w")}


def bin_dimension(values, number_of_bins=NUMBER_OF_BINS):
    edges = np.quantile(values, np.linspace(0, 1, number_of_bins + 1)[1:-1])
    return np.searchsorted(edges, values)


def entropy(labels):
    counts = pd.Series(labels).value_counts().to_numpy()
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log(probabilities)).sum())


def mutual_information_matrix(latent, cells, factors=FACTORS):
    binned = [bin_dimension(latent[:, dimension]) for dimension in range(latent.shape[1])]
    columns = []
    for factor in factors:
        labels = cells[factor].astype(str).to_numpy()
        columns.append([mutual_info_score(labels, column) for column in binned])
    return np.array(columns).T


def mutual_information_gap(information_matrix, cells, factors=FACTORS):
    rows = []
    for index, factor in enumerate(factors):
        labels = cells[factor].astype(str).to_numpy()
        information = np.sort(information_matrix[:, index])[::-1]
        rows.append(dict(factor=factor, mig=(information[0] - information[1]) / entropy(labels),
                         best_dimension_information=information[0] / entropy(labels)))
    return pd.DataFrame(rows)


def modularity_scores(information_matrix, factors=FACTORS):
    rows = []
    for dimension, information in enumerate(information_matrix):
        largest = information.max()
        template = np.where(np.arange(len(factors)) == information.argmax(), largest, 0)
        if largest > 0:
            deviation = ((information - template) ** 2).sum() / (largest ** 2 * (len(factors) - 1))
        else:
            deviation = 1.0
        rows.append(dict(dimension=dimension, modularity=1 - deviation, top_factor=factors[information.argmax()],
                         top_factor_information=largest))
    return pd.DataFrame(rows)


def fit_factor(latent, labels, groups, seed=SEED):
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=seed)
    train, test = next(split.split(latent, labels, groups))
    scaler = StandardScaler().fit(latent[train])
    model = LogisticRegression(max_iter=2000)
    model.fit(scaler.transform(latent[train]), labels[train])
    importance = np.abs(model.coef_).mean(axis=0)
    accuracy = balanced_accuracy_score(labels[test], model.predict(scaler.transform(latent[test])))
    explicitness = mean_area_under_curve(model, scaler.transform(latent[test]), labels[test])
    return importance, accuracy, explicitness


def mean_area_under_curve(model, test_latent, test_labels):
    probabilities = model.predict_proba(test_latent)
    if len(model.classes_) == 2:
        return float(roc_auc_score(test_labels == model.classes_[1], probabilities[:, 1]))
    areas = []
    for index, value in enumerate(model.classes_):
        is_value = test_labels == value
        if 0 < is_value.sum() < len(is_value):
            areas.append(roc_auc_score(is_value, probabilities[:, index]))
    return float(np.mean(areas))


def importance_matrix(latent, cells, factors=FACTORS):
    groups = cells["sample"].to_numpy()
    columns, accuracies, explicitness = [], {}, {}
    for factor in factors:
        importance, accuracy, area = fit_factor(latent, cells[factor].astype(str).to_numpy(), groups)
        columns.append(importance)
        accuracies[factor] = accuracy
        explicitness[factor] = area
    return np.column_stack(columns), accuracies, explicitness


def normalised_entropy(probabilities, base):
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(base))


def dci_scores(importance, accuracies, factors=FACTORS):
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


def block_shares(z, w, cells, factors=FACTORS):
    importance, accuracies, _ = importance_matrix(np.hstack([z, w]), cells, factors)
    in_w = importance[z.shape[1]:].sum(axis=0) / importance.sum(axis=0)
    return pd.DataFrame(dict(factor=factors, share_in_w=in_w,
                             informativeness_z_and_w=[accuracies[factor] for factor in factors]))


def draw_cells(number_of_cells, total, seed=SEED):
    generator = np.random.default_rng(seed)
    return np.sort(generator.choice(total, size=min(number_of_cells, total), replace=False))


def run(latents, cells):
    chosen = draw_cells(CELLS_FOR_DCI, len(cells))
    chosen_cells = cells.iloc[chosen].reset_index(drop=True)
    mig_tables, dci_tables, block_tables, modularity_tables, explicitness_tables = [], [], [], [], []
    for model_name, latent in latents.items():
        print(f"{model_name}: {latent.shape[1]} dimensions")
        information = mutual_information_matrix(latent, cells)
        mig_tables.append(mutual_information_gap(information, cells).assign(model=model_name))
        factor_entropies = np.array([entropy(cells[factor].astype(str)) for factor in FACTORS])
        raw = modularity_scores(information)
        normalised = modularity_scores(information / factor_entropies)
        raw["modularity_normalised"] = normalised["modularity"]
        raw["top_factor_normalised"] = normalised["top_factor"]
        modularity_tables.append(raw.assign(model=model_name))
        importance, accuracies, explicitness = importance_matrix(latent[chosen], chosen_cells)
        dci_tables.append(dci_scores(importance, accuracies).assign(model=model_name))
        explicitness_tables.append(pd.DataFrame(dict(factor=list(explicitness), explicitness=list(explicitness.values())))
                                   .assign(model=model_name))
    for pair_name, (z_name, w_name) in BLOCK_PAIRS.items():
        if z_name in latents and w_name in latents:
            block_tables.append(block_shares(latents[z_name][chosen], latents[w_name][chosen], chosen_cells)
                                .assign(model=pair_name))
    return dict(mig=pd.concat(mig_tables, ignore_index=True), dci=pd.concat(dci_tables, ignore_index=True),
                block=pd.concat(block_tables, ignore_index=True),
                modularity=pd.concat(modularity_tables, ignore_index=True),
                explicitness=pd.concat(explicitness_tables, ignore_index=True))
