"""Compare latent spaces side by side: 2-D views, factor analysis and how well the species can be told apart.

    scores = latent_comparison.species_separation(latent, adata.obs)          # one dict of accuracies
    table = latent_comparison.compare(latents, adata.obs)                       # one row per model
    latent_comparison.plot_comparison(latents, adata.obs, table, factor_tables, coordinates, file_path)

Species separation: logistic regression (on standardised coordinates) guesses each cell's species from its latent
coordinates.
    logistic_5_fold                balanced accuracy, 5 folds (StratifiedGroupKFold, shuffle, random_state 0) with
                                   the sample as the group, so cells of one sample are never in training and test
    logistic_leave_dataset_out     accuracy on a whole study left out of training (each study is one species, so
                                   this asks: can a new dataset's species be told from its latent position?)
    shared_cell_types              species balanced accuracy inside each cell type found in both species (at least
                                   MINIMUM_CELLS cells in each; "unassigned" and "*_only" left out), 5 folds grouped by
                                   sample (fewer when the rarer species has fewer than 5 samples), mean over cell types.
                                   Species-only cell types cannot be mixed, so this is the score that can reach 0.5.
    cell_type_accuracy             balanced accuracy of guessing the cell type on the same shared cell types, 5 folds
                                   grouped by sample. Shows the biology is kept: a space that collapses everything would
                                   hide the species (0.5) but also lose the cell types.
0.5 means the species cannot be told apart. For a shared space (z) low is better; for a species space (w) high is expected.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score

import factor_model

NUMBER_OF_FOLDS = 5
MINIMUM_CELLS = 20            # cells of each species a cell type needs to count as shared
MODEL_COLORS = {"PCA": "#888888", "pPCA": "#444444", "scGen": "#2f6fbf", "scVI": "#8e5ab5",
                "DisCoVR z": "#2a9d55", "DisCoVR w": "#9fd8b0", "conformal AE z": "#c8632b", "conformal AE w": "#f0b48a"}
SPECIES_COLORS = {"mouse": "#7a4fa3", "zebrafish": "#2a9d55"}
CELL_TYPE_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990",
                    "#9a6324", "#800000", "#808000", "#000075", "#ffe119", "#fabed4", "#aaffc3", "#dcbeff",
                    "#bfef45", "#ffd8b1"]
OTHER = "other"
SHORT_FACTOR_NAMES = {"outcome": "outcome", "residual": "not explained"}    # short names keep the legend narrow
SCORE_NAMES = {"logistic_5_fold": "species\n5 folds",
               "logistic_leave_dataset_out": "species\nleave dataset out",
               "shared_cell_types": "species within\nshared cell types",
               "cell_type_accuracy": "cell type accuracy\n(higher = biology kept)"}


# ---------------- species separation ----------------
def classifiers():
    return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))}


def species_separation(latent, obs, species_column="species", sample_column="sample", dataset_column="study"):
    latent = np.asarray(latent, dtype=np.float64)
    species = obs[species_column].astype(str).to_numpy()
    samples = obs[sample_column].astype(str).to_numpy()
    datasets = obs[dataset_column].astype(str).to_numpy()
    scores = {}
    folds = StratifiedGroupKFold(n_splits=NUMBER_OF_FOLDS, shuffle=True, random_state=0)
    for name, classifier in classifiers().items():
        fold_scores = []
        for train, test in folds.split(latent, species, groups=samples):
            classifier.fit(latent[train], species[train])
            fold_scores.append(balanced_accuracy_score(species[test], classifier.predict(latent[test])))
        scores[f"{name}_5_fold"] = float(np.mean(fold_scores))

        dataset_scores = []
        for dataset in np.unique(datasets):
            test = datasets == dataset
            classifier.fit(latent[~test], species[~test])
            dataset_scores.append(accuracy_score(species[test], classifier.predict(latent[test])))
        scores[f"{name}_leave_dataset_out"] = float(np.mean(dataset_scores))
    scores.update(shared_cell_type_scores(latent, obs, species_column, sample_column))
    return scores


def shared_cell_types(obs, species_column="species", cell_type_column="cell_type"):
    """Cell types with at least MINIMUM_CELLS cells in every species, leaving out "unassigned" and "*_only"."""
    cell_types = obs[cell_type_column].astype(str)
    counts = pd.crosstab(cell_types, obs[species_column].astype(str))
    named = [name for name in counts.index if name != "unassigned" and "_only" not in name]
    return [name for name in named if (counts.loc[name] >= MINIMUM_CELLS).all()]


def grouped_balanced_accuracy(latent, labels, groups, number_of_folds):
    """Balanced accuracy of logistic regression, mean over folds that keep every sample in one fold."""
    folds = StratifiedGroupKFold(n_splits=number_of_folds, shuffle=True, random_state=0)
    fold_scores = []
    for train, test in folds.split(latent, labels, groups=groups):
        if len(np.unique(labels[train])) < 2:
            continue
        classifier = classifiers()["logistic"]
        classifier.fit(latent[train], labels[train])
        fold_scores.append(balanced_accuracy_score(labels[test], classifier.predict(latent[test])))
    return float(np.mean(fold_scores)) if fold_scores else np.nan


def shared_cell_type_scores(latent, obs, species_column="species", sample_column="sample", cell_type_column="cell_type"):
    latent = np.asarray(latent, dtype=np.float64)
    species = obs[species_column].astype(str).to_numpy()
    samples = obs[sample_column].astype(str).to_numpy()
    cell_types = obs[cell_type_column].astype(str).to_numpy()
    shared = shared_cell_types(obs, species_column, cell_type_column)
    per_cell_type = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # small cell types give "fewer members than folds" warnings
        for cell_type in shared:
            rows = cell_types == cell_type
            samples_of_rarer_species = min(len(np.unique(samples[rows & (species == one)])) for one in np.unique(species))
            number_of_folds = min(NUMBER_OF_FOLDS, samples_of_rarer_species)
            if number_of_folds < 2:
                continue
            per_cell_type.append(grouped_balanced_accuracy(latent[rows], species[rows], samples[rows], number_of_folds))
        rows = np.isin(cell_types, shared)
        cell_type_accuracy = grouped_balanced_accuracy(latent[rows], cell_types[rows], samples[rows], NUMBER_OF_FOLDS)
    return dict(shared_cell_types=float(np.nanmean(per_cell_type)), cell_type_accuracy=cell_type_accuracy)


def compare(latents, obs):
    """One row per model: the three species separation scores and the cell type accuracy."""
    rows = []
    for model_name, latent in latents.items():
        rows.append(dict(model=model_name, **species_separation(latent, obs)))
        print(model_name, "species separation done")
    return pd.DataFrame(rows).set_index("model")


def factor_tables(latents, obs):
    return [factor_model.partition(latent, obs, model_name=model_name) for model_name, latent in latents.items()]


# ---------------- figure ----------------
def cell_type_groups(obs):
    cell_type = obs["cell_type"].astype(str)
    grouped = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
    named = sorted(name for name in set(grouped) if name != OTHER)
    colors = dict(zip(named, CELL_TYPE_COLORS))
    colors[OTHER] = "#cccccc"
    return pd.Series(grouped, index=obs.index), colors


def plot_views(axes, coordinates, model_names, obs, scores, seed=0):
    """Two rows of 2-D views (colored by species, by cell type), one column per model."""
    cell_types, type_colors = cell_type_groups(obs)
    order = np.random.default_rng(seed).permutation(len(obs))
    rows = [(obs["species"].astype(str).to_numpy(), SPECIES_COLORS), (cell_types.to_numpy(), type_colors)]
    for column, model_name in enumerate(model_names):
        x = coordinates[f"{model_name}_umap_1"].to_numpy()[order]
        y = coordinates[f"{model_name}_umap_2"].to_numpy()[order]
        for row, (labels, colors) in enumerate(rows):
            axis = axes[row][column]
            shuffled = labels[order]
            for group, color in sorted(colors.items(), key=lambda pair: pair[0] != OTHER):
                chosen = shuffled == group
                axis.scatter(x[chosen], y[chosen], s=0.6, color=color, alpha=0.8, linewidth=0, rasterized=True,
                             label=group.replace("_", " "))
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(f"{model_name}\nspecies acc. (5 folds) {scores.loc[model_name, 'logistic_5_fold']:.2f}",
                               fontsize=9)
            if column == 0:
                axis.set_ylabel(["UMAP, by species", "UMAP, by cell type"][row], fontsize=9)


def plot_factor_bars(axis, tables):
    combined = pd.concat(tables, ignore_index=True)
    wide = combined.pivot(index="model", columns="factor", values="added").fillna(0)
    wide = wide.loc[combined["model"].drop_duplicates()]
    order = [factor for factor in factor_model.FACTORS + ["residual"] if factor in wide.columns]
    bottom = np.zeros(len(wide))
    for factor in order:
        axis.bar(range(len(wide)), wide[factor], bottom=bottom, color=factor_model.FACTOR_COLORS[factor],
                 label=SHORT_FACTOR_NAMES.get(factor, factor_model.FACTOR_NAMES[factor]), width=0.7)
        bottom += wide[factor].to_numpy()
    axis.set_xticks(range(len(wide)), wide.index, rotation=35, ha="right", fontsize=8)
    axis.set_ylim(0, 1)
    axis.set_ylabel("fraction of latent variance", fontsize=9)
    axis.set_title("Factor analysis\nwhere each space's variation comes from", loc="left", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)


def plot_separation_bars(axis, scores):
    metrics = list(SCORE_NAMES)
    width = 0.8 / len(scores)
    for number, model_name in enumerate(scores.index):
        positions = np.arange(len(metrics)) + (number - (len(scores) - 1) / 2) * width
        axis.bar(positions, scores.loc[model_name, metrics], width=width, label=model_name,
                 color=MODEL_COLORS.get(model_name, "#999999"), edgecolor="white", linewidth=0.4)
    axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8, label="chance (0.5)")
    axis.set_xticks(range(len(metrics)), [SCORE_NAMES[metric] for metric in metrics], fontsize=7.5)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("balanced accuracy", fontsize=9)
    axis.set_title("Logistic regression accuracy\nspecies: 0.5 = hidden, 1 = separated", loc="left", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)


def plot_comparison(coordinates, obs, scores, tables, file_path=None, seed=0):
    """Top: UMAP of every latent space (by species, by cell type). Bottom: factor analysis and species separation.
    coordinates: integration.umap_coordinates(latents, obs); scores: compare(); tables: factor_tables()."""
    model_names = list(scores.index)
    count = len(model_names)
    figure = plt.figure(figsize=(max(2.1 * count + 1.5, 15), 11.5))
    grid = GridSpec(4, count, figure=figure, height_ratios=[1, 1, 0.5, 1.45], hspace=0.2, wspace=0.05)
    axes = [[figure.add_subplot(grid[row, column]) for column in range(count)] for row in range(2)]
    plot_views(axes, coordinates, model_names, obs, scores, seed)

    # legends of the views go in their own row, so they never cover a panel
    legend_row = grid[2, :].subgridspec(1, 2, width_ratios=[1, 5])
    for row, (cell, title, columns) in enumerate([(legend_row[0], "species", 1), (legend_row[1], "cell type", 6)]):
        legend_axis = figure.add_subplot(cell)
        legend_axis.axis("off")
        handles, labels = axes[row][0].get_legend_handles_labels()
        legend_axis.legend(handles, labels, loc="center left", ncol=columns, frameon=False, markerscale=8,
                           fontsize=7.5, title=title, title_fontsize=8, columnspacing=1.0, handletextpad=0.2)

    # columns: factor bars, factor legend, empty gap, separation bars, separation legend
    bottom = grid[3, :].subgridspec(1, 5, width_ratios=[1, 0.38, 0.22, 1.25, 0.34], wspace=0.05)
    factor_axis = figure.add_subplot(bottom[0])
    plot_factor_bars(factor_axis, tables)
    factor_legend = figure.add_subplot(bottom[1])
    factor_legend.axis("off")
    handles, labels = factor_axis.get_legend_handles_labels()
    factor_legend.legend(handles[::-1], labels[::-1], loc="center left", frameon=False, fontsize=7.5)

    separation_axis = figure.add_subplot(bottom[3])
    plot_separation_bars(separation_axis, scores)
    separation_legend = figure.add_subplot(bottom[4])
    separation_legend.axis("off")
    handles, labels = separation_axis.get_legend_handles_labels()
    separation_legend.legend(handles, labels, loc="center left", frameon=False, fontsize=7.5)
    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file_path, dpi=250, bbox_inches="tight")
    return figure
