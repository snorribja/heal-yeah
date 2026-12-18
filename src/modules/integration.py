import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, balanced_accuracy_score

NUMBER_OF_NEIGHBOURS = 30
SILHOUETTE_CELLS = 5000
LATENT_DIMENSIONS_SCVI = 30
SCVI_MAX_EPOCHS = 200
SCANVI_MAX_EPOCHS = 20


def harmony(latent, obs, batch_columns=("study",), seed=0):
    import harmonypy
    result = harmonypy.run_harmony(np.asarray(latent, dtype=np.float64), obs.reset_index(drop=True),
                                   list(batch_columns), random_state=seed, verbose=False)
    corrected = np.asarray(result.Z_corr)
    return corrected.T if corrected.shape[0] != len(obs) else corrected


def remove_study_shift(latent, obs, group_column="species", study_column="study", cell_type_column="cell_type",
                       injured_column="injured"):
    latent = np.asarray(latent, dtype=np.float64)
    corrected = latent.copy()
    obs = obs.reset_index(drop=True)
    uninjured = ~obs[injured_column].astype(bool).to_numpy()
    groups = obs[group_column].astype(str) if group_column else pd.Series("all", index=obs.index)

    for group in groups.unique():
        in_group = (groups == group).to_numpy()
        group_average = latent[in_group & uninjured].mean(axis=0)
        for study in obs.loc[in_group, study_column].unique():
            in_study = in_group & (obs[study_column] == study).to_numpy()
            study_shift = group_average - latent[in_study & uninjured].mean(axis=0)
            for cell_type in obs.loc[in_study, cell_type_column].unique():
                in_type = in_study & (obs[cell_type_column] == cell_type).to_numpy()
                reference = in_group & uninjured & (obs[cell_type_column] == cell_type).to_numpy()
                own = in_type & uninjured
                if own.sum() >= 5:
                    shift = latent[reference].mean(axis=0) - latent[own].mean(axis=0)
                else:
                    shift = study_shift
                corrected[in_type] = latent[in_type] + shift
    return corrected


class ScVI:
    name = "scvi"
    can_decode = False

    def __init__(self, batch_column="study", labels_column=None, latent_dimensions=LATENT_DIMENSIONS_SCVI,
                 max_epochs=SCVI_MAX_EPOCHS):
        self.batch_column = batch_column
        self.labels_column = labels_column
        self.latent_dimensions = latent_dimensions
        self.max_epochs = max_epochs

    def fit(self, adata, seed=0):
        import scvi
        scvi.settings.seed = seed
        self.adata = adata.copy()
        if self.labels_column:
            self.adata.obs[self.labels_column] = self.adata.obs[self.labels_column].astype(str)
            scvi.model.SCVI.setup_anndata(self.adata, layer="counts", batch_key=self.batch_column,
                                          labels_key=self.labels_column)
        else:
            scvi.model.SCVI.setup_anndata(self.adata, layer="counts", batch_key=self.batch_column)
        self.model = scvi.model.SCVI(self.adata, n_latent=self.latent_dimensions)
        self.model.train(max_epochs=self.max_epochs, early_stopping=True, accelerator="cpu")
        if self.labels_column:
            self.model = scvi.model.SCANVI.from_scvi_model(self.model, unlabeled_category="unassigned")
            self.model.train(max_epochs=SCANVI_MAX_EPOCHS, accelerator="cpu")
        return self

    def embed(self, adata):
        latent = self.model.get_latent_representation(self.adata)
        return latent[self.adata.obs_names.get_indexer(adata.obs_names)]


def neighbour_indices(latent, number_of_neighbours=NUMBER_OF_NEIGHBOURS):
    search = NearestNeighbors(n_neighbors=number_of_neighbours + 1).fit(latent)
    return search.kneighbors(latent, return_distance=False)[:, 1:]


def inverse_simpson(neighbours, labels):
    codes, levels = pd.factorize(labels)
    neighbour_codes = codes[neighbours]
    shares = np.stack([(neighbour_codes == level).mean(axis=1) for level in range(len(levels))], axis=1)
    return 1 / (shares ** 2).sum(axis=1)


def scaled_lisi(neighbours, labels):
    number_of_labels = pd.Series(labels).nunique()
    if number_of_labels < 2:
        return np.full(len(labels), np.nan)
    return (inverse_simpson(neighbours, labels) - 1) / (number_of_labels - 1)


def shared_cell_types(obs, species_column="species", cell_type_column="cell_type"):
    counts = pd.crosstab(obs[cell_type_column].astype(str), obs[species_column].astype(str))
    shared = counts[(counts >= 10).all(axis=1)].index
    return [cell_type for cell_type in shared if cell_type != "unassigned" and "_only" not in cell_type]


def integration_scores(latent, obs, seed=0, species_column="species", study_column="study", cell_type_column="cell_type"):
    obs = obs.reset_index(drop=True)
    latent = np.asarray(latent, dtype=np.float64)
    shared = obs[cell_type_column].astype(str).isin(shared_cell_types(obs, species_column, cell_type_column)).to_numpy()
    latent, obs = latent[shared], obs[shared].reset_index(drop=True)
    species = obs[species_column].astype(str).to_numpy()
    studies = obs[study_column].astype(str).to_numpy()
    cell_types = obs[cell_type_column].astype(str).to_numpy()

    neighbours = neighbour_indices(latent)
    species_mixing = scaled_lisi(neighbours, species)
    cell_type_purity = 1 - scaled_lisi(neighbours, cell_types)

    study_mixing = np.full(len(obs), np.nan)
    for one_species in np.unique(species):
        rows = np.where(species == one_species)[0]
        study_mixing[rows] = scaled_lisi(neighbour_indices(latent[rows]), studies[rows])

    neighbour_share_zebrafish = (species[neighbours] == "zebrafish").mean(axis=1)
    guessed = np.where(neighbour_share_zebrafish > 0.5, "zebrafish", "mouse")
    species_knn_accuracy = balanced_accuracy_score(species, guessed)

    random = np.random.default_rng(seed)
    subset = random.choice(len(obs), size=min(SILHOUETTE_CELLS, len(obs)), replace=False)
    cell_type_silhouette = silhouette_score(latent[subset], cell_types[subset], metric="cosine")

    per_cell = pd.DataFrame(dict(cell_type=cell_types, species_mixing=species_mixing, study_mixing=study_mixing,
                                 cell_type_purity=cell_type_purity))
    per_cell_type = per_cell.groupby("cell_type").mean()
    summary = dict(species_mixing=per_cell_type["species_mixing"].mean(),
                   study_mixing=per_cell_type["study_mixing"].mean(),
                   cell_type_purity=per_cell_type["cell_type_purity"].mean(),
                   cell_type_silhouette=cell_type_silhouette,
                   species_knn_accuracy=species_knn_accuracy)
    return summary, per_cell_type


def umap_coordinates(latents, obs, seed=0):
    coordinates = obs[["species", "study", "tissue", "cell_type", "injured"]].copy()
    for model_name, latent in latents.items():
        cells = ad.AnnData(np.zeros((len(obs), 1), dtype=np.float32), obs=obs[[]].copy())
        cells.obsm["latent"] = np.asarray(latent, dtype=np.float32)
        sc.pp.neighbors(cells, use_rep="latent", transformer="sklearn", random_state=seed)
        sc.tl.umap(cells, random_state=seed)
        coordinates[f"{model_name}_umap_1"] = cells.obsm["X_umap"][:, 0]
        coordinates[f"{model_name}_umap_2"] = cells.obsm["X_umap"][:, 1]
        print(model_name, "UMAP done")
    return coordinates

DISTINCT_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990",
                   "#9a6324", "#800000", "#808000", "#000075", "#ffe119", "#fabed4", "#aaffc3", "#dcbeff",
                   "#bfef45", "#ffd8b1"]
SPECIES_COLORS = {"mouse": "#7a4fa3", "zebrafish": "#2a9d55"}
STUDY_COLORS = {"GSE153480": "#3b1f5e", "GSE135985": "#8e6cc4", "GSE155678": "#c9b3ec",
                "GSE145980": "#0f5c2e", "GSE137971": "#3fae64", "GSE306419": "#a6dfb5"}
OTHER = "other"

def plot_umap_grid(coordinates, model_names, scores, file_path=None, seed=0, axes_names=("umap_1", "umap_2"),
                   extra_titles=None, panel_width=2.1):
    coordinates = coordinates.copy()
    cell_type = coordinates["cell_type"].astype(str)
    coordinates["cell_type_plot"] = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
    named_types = sorted(group for group in coordinates["cell_type_plot"].unique() if group != OTHER)
    type_colors = dict(zip(named_types, DISTINCT_COLORS))
    type_colors[OTHER] = "#cccccc"
    coordinates["study_plot"] = coordinates["study"].astype(str)
    study_colors = {study: color for study, color in STUDY_COLORS.items() if study in set(coordinates["study_plot"])}
    tissue = coordinates.groupby("study_plot")["tissue"].first()
    species = coordinates.groupby("study_plot")["species"].first()
    study_names = {study: f"{species[study]} {tissue[study]} ({study})".replace("_", " ") for study in study_colors}
    shuffled = coordinates.iloc[np.random.default_rng(seed).permutation(len(coordinates))]
    scores = scores.set_index("model")

    rows = [("species", SPECIES_COLORS, "species", {}), ("study_plot", study_colors, "study", study_names),
            ("cell_type_plot", type_colors, "cell type", {})]
    figure, axes = plt.subplots(len(rows), len(model_names), figsize=(panel_width * len(model_names), panel_width * len(rows) + 0.9),
                                gridspec_kw=dict(wspace=0.05, hspace=0.08), squeeze=False)
    for column, model_name in enumerate(model_names):
        for row, (color_column, colors, _, names) in enumerate(rows):
            axis = axes[row, column]
            for group, color in sorted(colors.items(), key=lambda pair: pair[0] != OTHER):
                cells = shuffled[shuffled[color_column].astype(str) == group]
                axis.scatter(cells[f"{model_name}_{axes_names[0]}"], cells[f"{model_name}_{axes_names[1]}"], s=0.8, color=color,
                             alpha=0.8, linewidth=0, rasterized=True, label=names.get(group, group.replace("_", " ")))
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                extra = f"\n{extra_titles[model_name]}" if extra_titles else ""
                axis.set_title(f"{model_name}\nspecies mixing {scores.loc[model_name, 'species_mixing']:.2f}\n"
                               f"cell type purity {scores.loc[model_name, 'cell_type_purity']:.2f}{extra}", fontsize=8)
            if column == 0:
                axis.set_ylabel(f"colored by {rows[row][2]}", fontsize=9)
    positions = [0.02, 0.17, 0.42]
    for (row, (_, _, title, _)), left in zip(enumerate(rows), positions):
        handles, labels = axes[row, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(left, 0.06), frameon=False, markerscale=7,
                      fontsize=7, ncol=1 if row < 2 else 4, columnspacing=0.8, handletextpad=0.2, title=title, title_fontsize=8)
    if file_path:
        figure.savefig(file_path, dpi=300, bbox_inches="tight")
    return figure

def pca_after_correction(adata, number_of_components=50):
    import pca
    values = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    versions = {"uncorrected": values,
                "studies corrected within species": remove_study_shift(values, adata.obs),
                "all studies corrected (display only)": remove_study_shift(values, adata.obs, group_column=None)}
    latents, variance_shares = {}, {}
    for name, corrected in versions.items():
        corrected_adata = ad.AnnData(corrected.astype(np.float32), obs=adata.obs[[]].copy(), var=adata.var[[]].copy())
        model = pca.PCA(number_of_components).fit(corrected_adata)
        latents[name] = model.embed(corrected_adata)
        variance_shares[name] = model.explained_variance_ratio.numpy()
    latents["Harmony (study)"] = harmony(latents["uncorrected"], adata.obs, ["study"])
    variance_shares["Harmony (study)"] = None
    return latents, variance_shares


def plot_pca_grid(latents, variance_shares, obs, scores, file_path=None, seed=0):
    coordinates = obs[["species", "study", "tissue", "cell_type"]].copy()
    extra_titles = {}
    for name, latent in latents.items():
        coordinates[f"{name}_PC1"] = latent[:, 0]
        coordinates[f"{name}_PC2"] = latent[:, 1]
        shares = variance_shares.get(name)
        extra_titles[name] = (f"PC1 {100 * shares[0]:.1f}%, PC2 {100 * shares[1]:.1f}%" if shares is not None
                              else "first two Harmony dimensions")
    return plot_umap_grid(coordinates, list(latents), scores, file_path=file_path, seed=seed,
                          axes_names=("PC1", "PC2"), extra_titles=extra_titles, panel_width=2.8)


SCORE_TITLES = {"species_mixing": "species mixing\n(iLISI, 1 best)", "study_mixing": "study mixing within species\n(iLISI, 1 best)",
                "cell_type_purity": "cell type purity\n(1 - cLISI, 1 best)", "cell_type_silhouette": "cell type silhouette\n(1 best)",
                "species_knn_accuracy": "species from neighbours\n(0.5 = mixed)"}

def plot_scores(scores, file_path=None):
    figure, axes = plt.subplots(1, len(SCORE_TITLES), figsize=(3.0 * len(SCORE_TITLES), 3.4), gridspec_kw=dict(wspace=0.3))
    colors = plt.cm.tab10(np.arange(len(scores)))
    for axis, (column, title) in zip(axes, SCORE_TITLES.items()):
        axis.barh(np.arange(len(scores)), scores[column], color=colors)
        axis.set_yticks(np.arange(len(scores)), scores["model"] if axis is axes[0] else [], fontsize=8)
        axis.invert_yaxis()
        axis.set_title(title, fontsize=9)
        axis.set_xlim(min(0, scores[column].min() * 1.1), 1.12)
        axis.set_xticks([0, 0.5, 1])
        if column == "species_knn_accuracy":
            axis.axvline(0.5, color="black", linewidth=0.6, linestyle="--")
        for number, value in enumerate(scores[column]):
            axis.text(max(value, 0) + 0.01, number, f"{value:.2f}", va="center", fontsize=7)
        axis.spines[["top", "right"]].set_visible(False)
    if file_path:
        figure.savefig(file_path, dpi=300, bbox_inches="tight")
    return figure


def latent_pca(latent, number_of_components=2):
    centered = np.asarray(latent, dtype=np.float64) - np.asarray(latent, dtype=np.float64).mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    shares = singular_values ** 2 / (singular_values ** 2).sum()
    return centered @ right_vectors[:number_of_components].T, shares[:number_of_components]


def plot_latent_pca_by_correction(latents, obs, scores, color_column="species", file_path=None, seed=0):
    models = list(latents)
    corrections = list(latents[models[0]])
    if color_column == "species":
        colors, labels = SPECIES_COLORS, {}
        groups = obs["species"].astype(str).to_numpy()
    else:
        cell_type = obs["cell_type"].astype(str)
        groups = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
        named_types = sorted(group for group in set(groups) if group != OTHER)
        colors = dict(zip(named_types, DISTINCT_COLORS))
        colors[OTHER] = "#cccccc"
    order = np.random.default_rng(seed).permutation(len(obs))
    scores = scores.set_index(["model", "correction"])
    figure, axes = plt.subplots(len(models), len(corrections), figsize=(2.7 * len(corrections), 2.6 * len(models) + 0.8),
                                gridspec_kw=dict(wspace=0.08, hspace=0.35), squeeze=False)
    for row, model_name in enumerate(models):
        for column, correction in enumerate(corrections):
            axis = axes[row, column]
            points, shares = latent_pca(latents[model_name][correction])
            points, panel_groups = points[order], groups[order]
            for group, color in sorted(colors.items(), key=lambda pair: pair[0] != OTHER):
                chosen = panel_groups == group
                axis.scatter(points[chosen, 0], points[chosen, 1], s=0.6, color=color, alpha=0.7, linewidth=0,
                             rasterized=True, label=group.replace("_", " "))
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel(f"PC1 {100 * shares[0]:.0f}%", fontsize=7, labelpad=1)
            mixing = scores.loc[(model_name, correction), "species_mixing"]
            axis.set_title(f"{model_name}, {correction}\nspecies mixing {mixing:.2f}", fontsize=8)
            if column == 0:
                axis.set_ylabel(f"PC2 {100 * shares[1]:.0f}%", fontsize=7, labelpad=1)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.06 if color_column == "species" else 0.07),
                  frameon=False, markerscale=8, fontsize=8, ncol=2 if color_column == "species" else 5,
                  title=color_column.replace("_", " "), title_fontsize=9)
    if file_path:
        figure.savefig(file_path, dpi=300, bbox_inches="tight")
    return figure


def plot_original_and_latent_pca(original, latents, obs, scores, color_column="species", file_path=None, seed=0):
    columns = {"original data (PCA)": original, **latents}
    corrections = list(original)
    if color_column == "species":
        groups = obs["species"].astype(str).to_numpy()
        colors = SPECIES_COLORS
    else:
        cell_type = obs["cell_type"].astype(str)
        groups = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
        colors = dict(zip(sorted(group for group in set(groups) if group != OTHER), DISTINCT_COLORS))
        colors[OTHER] = "#cccccc"
    order = np.random.default_rng(seed).permutation(len(obs))
    scores = scores.set_index(["model", "correction"])
    figure, axes = plt.subplots(len(corrections), len(columns), figsize=(2.6 * len(columns), 2.7 * len(corrections) + 0.8),
                                gridspec_kw=dict(wspace=0.08, hspace=0.3), squeeze=False)
    for column, (name, versions) in enumerate(columns.items()):
        for row, correction in enumerate(corrections):
            axis = axes[row, column]
            points, shares = latent_pca(versions[correction])
            points, panel_groups = points[order], groups[order]
            for group, color in sorted(colors.items(), key=lambda pair: pair[0] != OTHER):
                chosen = panel_groups == group
                axis.scatter(points[chosen, 0], points[chosen, 1], s=0.6, color=color, alpha=0.7, linewidth=0,
                             rasterized=True, label=group.replace("_", " "))
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel(f"PC1 {100 * shares[0]:.0f}%, PC2 {100 * shares[1]:.0f}%", fontsize=7, labelpad=1)
            mixing = scores.loc[(name, correction), "species_mixing"]
            title = f"{name}\n" if row == 0 else ""
            axis.set_title(f"{title}species mixing {mixing:.2f}", fontsize=8)
            if column == 0:
                axis.annotate(correction, xy=(-0.12, 0.5), xycoords="axes fraction", rotation=90, ha="center",
                              va="center", fontsize=10)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.04), frameon=False, markerscale=8,
                  fontsize=8, ncol=2 if color_column == "species" else 6, title=color_column.replace("_", " "),
                  title_fontsize=9)
    if file_path:
        figure.savefig(file_path, dpi=300, bbox_inches="tight")
    return figure


def two_dimensional_views(latent, seed=0):
    cells = ad.AnnData(np.zeros((len(latent), 1), dtype=np.float32))
    cells.obsm["latent"] = np.asarray(latent, dtype=np.float32)
    sc.pp.neighbors(cells, use_rep="latent", transformer="sklearn", random_state=seed)
    sc.tl.umap(cells, random_state=seed)
    sc.tl.tsne(cells, use_rep="latent", random_state=seed)
    return {"PCA": latent_pca(latent)[0], "UMAP": cells.obsm["X_umap"], "t-SNE": cells.obsm["X_tsne"]}


def plot_views_grid(views, obs, scores, color_column="species", file_path=None, seed=0):
    models = list(views)
    columns = [(correction, view) for correction in views[models[0]] for view in views[models[0]][correction]]
    if color_column == "species":
        groups = obs["species"].astype(str).to_numpy()
        colors = SPECIES_COLORS
    else:
        cell_type = obs["cell_type"].astype(str)
        groups = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
        colors = dict(zip(sorted(group for group in set(groups) if group != OTHER), DISTINCT_COLORS))
        colors[OTHER] = "#cccccc"
    order = np.random.default_rng(seed).permutation(len(obs))
    scores = scores.set_index(["model", "correction"])
    figure, axes = plt.subplots(len(models), len(columns), figsize=(2.0 * len(columns), 2.1 * len(models) + 0.8),
                                gridspec_kw=dict(wspace=0.06, hspace=0.25), squeeze=False)
    for row, model_name in enumerate(models):
        for column, (correction, view) in enumerate(columns):
            axis = axes[row, column]
            points, panel_groups = views[model_name][correction][view][order], groups[order]
            for group, color in sorted(colors.items(), key=lambda pair: pair[0] != OTHER):
                chosen = panel_groups == group
                axis.scatter(points[chosen, 0], points[chosen, 1], s=0.4, color=color, alpha=0.7, linewidth=0,
                             rasterized=True, label=group.replace("_", " "))
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(f"{correction}\n{view}", fontsize=9)
            if column == 0:
                axis.set_ylabel(model_name, fontsize=9)
            if view == "PCA":
                mixing = scores.loc[(model_name, correction), "species_mixing"]
                axis.text(0.02, 0.98, f"mixing {mixing:.2f}", transform=axis.transAxes, fontsize=6.5, va="top")
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.05), frameon=False, markerscale=8,
                  fontsize=8, ncol=2 if color_column == "species" else 6, title=color_column.replace("_", " "),
                  title_fontsize=9)
    if file_path:
        figure.savefig(file_path, dpi=300, bbox_inches="tight")
    return figure


PHASE_COLORS = {"uninjured": "#bbbbbb", "early": "#f4a259", "mid": "#d1495b", "late": "#5c2a6b"}


def plot_shared_and_specific_pca(shared, specific, obs, scores=None, file_path=None, seed=0):
    cell_type = obs["cell_type"].astype(str)
    cell_type_groups = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
    type_colors = dict(zip(sorted(group for group in set(cell_type_groups) if group != OTHER), DISTINCT_COLORS))
    type_colors[OTHER] = "#cccccc"
    studies = obs["study"].astype(str)
    study_colors = {study: color for study, color in STUDY_COLORS.items() if study in set(studies)}
    study_names = obs.groupby(studies)[["species", "tissue"]].first()
    study_labels = {study: f"{study_names.loc[study, 'species']} {study_names.loc[study, 'tissue']} ({study})".replace("_", " ")
                    for study in study_colors}
    colorings = [("species", obs["species"].astype(str).to_numpy(), SPECIES_COLORS, {}),
                 ("cell type", cell_type_groups, type_colors, {}),
                 ("study", studies.to_numpy(), study_colors, study_labels),
                 ("injury phase", obs["phase"].astype(str).to_numpy(), PHASE_COLORS, {})]
    order = np.random.default_rng(seed).permutation(len(obs))
    figure, axes = plt.subplots(2, len(colorings), figsize=(3.0 * len(colorings), 6.4),
                                gridspec_kw=dict(wspace=0.06, hspace=0.12))
    for row, (name, latent) in enumerate([("z (shared)", shared), ("w (species-specific)", specific)]):
        points, shares = latent_pca(latent)
        points = points[order]
        for column, (title, groups, colors, labels) in enumerate(colorings):
            axis = axes[row, column]
            panel_groups = groups[order]
            for group, color in sorted(colors.items(), key=lambda pair: pair[0] not in (OTHER, "uninjured")):
                chosen = panel_groups == group
                axis.scatter(points[chosen, 0], points[chosen, 1], s=0.5, color=color, alpha=0.7, linewidth=0,
                             rasterized=True, label=labels.get(group, group.replace("_", " ")))
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel(f"PC1 {100 * shares[0]:.0f}%, PC2 {100 * shares[1]:.0f}%", fontsize=7, labelpad=1)
            if row == 0:
                axis.set_title(f"colored by {title}", fontsize=9)
            if column == 0:
                row_label = name + (f"\n{scores[name.split()[0]]}" if scores else "")
                axis.set_ylabel(row_label, fontsize=9)
    for column, (title, _, _, _) in enumerate(colorings):
        handles, names = axes[1, column].get_legend_handles_labels()
        box = axes[1, column].get_position()
        figure.legend(handles, names, loc="upper left", bbox_to_anchor=(box.x0, box.y0 - 0.04), frameon=False,
                      markerscale=8, fontsize=6.5, ncol=2 if title == "cell type" else 1, title=title,
                      title_fontsize=8, columnspacing=0.5, handletextpad=0.2)
    if file_path:
        figure.savefig(file_path, dpi=300, bbox_inches="tight")
    return figure
