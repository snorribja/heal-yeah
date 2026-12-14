"""Repeat the activation, model agreement, integration score and factor analysis figures with pPCA and scVI added.

Uses the latent spaces saved by the integration test (tests/test_integration.ipynb): the same 21,109 cells
(500 cells per sample, seed 0) embedded by PCA, probabilistic PCA (pPCA), scGen, scVI and DisCoVR z.
Nothing is refit here. Activation uses the same definition as scGen.activation_table (shift of the injured mean from
the uninjured mean, scaled by the uninjured spread), pooled over tissues per cell type and arm as in
make_activation_figures.py.
Needs outputs/integration/latents.npz and latent_pca_after_correction.npz (too big for git; copies are in the
project files under milestone3/integration/outputs/integration/).

Run from src/milestone3/tests/:
    python make_ppca_scvi_figures.py
Writes outputs/report_figures/ppca_scvi/.
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.append("../modules")
import preprocess_data
import factor_model

INTEGRATION_FOLDER = preprocess_data.RESULTS_FOLDER / "integration"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "report_figures" / "ppca_scvi"
MODELS = {"PCA": ("latents.npz", "PCA"), "pPCA": ("latent_pca_after_correction.npz", "PPCA|before"),
          "scGen": ("latents.npz", "scGen"), "scVI": ("latents.npz", "scVI"), "DisCoVR z": ("latents.npz", "DisCoVR z")}
MODEL_COLORS = {"PCA": "#888888", "pPCA": "#444444", "scGen": "#2f6fbf", "scVI": "#8e5ab5", "DisCoVR z": "#2a9d55"}
ARMS = [("zebrafish", "regenerating", "zebrafish\nregenerating"), ("mouse", "regenerating", "mouse\nregenerating"),
        ("mouse", "scarring", "mouse\nscarring")]
MIN_CELLS = 20


# ---------------- inputs ----------------
def load_cells():
    """Cell labels in the same order as the saved latents, with group, outcome and phase from design.csv."""
    cells = pd.read_csv(INTEGRATION_FOLDER / "umap_coordinates.csv", index_col=0,
                        usecols=["Unnamed: 0", "species", "study", "tissue", "cell_type", "injured"])
    cells["sample"] = [name.split("_")[0] for name in cells.index]
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").set_index("sample")
    for column in ["group", "outcome", "phase"]:
        cells[column] = cells["sample"].map(design[column])
    cells["injured"] = cells["injured"].astype(bool)
    return cells


def load_latents():
    latents = {}
    for model_name, (file_name, key) in MODELS.items():
        latents[model_name] = np.load(INTEGRATION_FOLDER / file_name)[key].astype(np.float64)
    return latents


# ---------------- activation ----------------
def sample_mean_shift(latent, cells, injured, uninjured):
    injured_mean = pd.DataFrame(latent[injured]).groupby(cells["sample"].to_numpy()[injured]).mean().mean()
    uninjured_mean = pd.DataFrame(latent[uninjured]).groupby(cells["sample"].to_numpy()[uninjured]).mean().mean()
    return (injured_mean - uninjured_mean).to_numpy()


def activation_table(latent, cells):
    """Activation per study, outcome, phase and cell type (same definition as scGen.activation_table)."""
    rows = []
    injured_all = cells["injured"].to_numpy()
    for (study, outcome, phase, cell_type), group in cells[injured_all].groupby(["study", "outcome", "phase", "cell_type"]):
        if "unassigned" in cell_type or "_only_" in cell_type:
            continue
        injured = cells.index.isin(group.index)
        uninjured = ((cells["study"] == study) & (cells["cell_type"] == cell_type)
                     & cells["group"].isin(group["group"].unique())).to_numpy() & ~injured_all
        if injured.sum() < MIN_CELLS or uninjured.sum() < MIN_CELLS:
            continue
        shift = sample_mean_shift(latent, cells, injured, uninjured)
        spread = np.maximum(latent[uninjured].std(axis=0), 1e-3)
        rows.append(dict(species=group["species"].iloc[0], study=study, outcome=outcome, phase=phase,
                         cell_type=cell_type, activation=float(np.sqrt(np.mean((shift / spread) ** 2)))))
    return pd.DataFrame(rows)


def pooled_activation(table):
    """Mean activation per cell type and arm, over tissues and phases."""
    table = table.copy()
    table["arm"] = table["species"] + "_" + table["outcome"]
    return table.groupby(["cell_type", "arm"])["activation"].mean().unstack()


def plot_activation_heatmap(pooled_tables, file_path):
    arm_columns = [f"{species}_{outcome}" for species, outcome, _ in ARMS]
    cell_types = list(pd.concat(pooled_tables.values()).groupby(level=0).mean().mean(axis=1)
                      .sort_values(ascending=False).index)
    figure, axes = plt.subplots(1, len(pooled_tables), figsize=(3.0 * len(pooled_tables) + 1.5, 0.42 * len(cell_types) + 1.6),
                                sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, (model_name, table) in zip(axes, pooled_tables.items()):
        values = table.reindex(index=cell_types, columns=arm_columns)
        scaled = values / np.nanmax(values.to_numpy())
        image = axis.imshow(scaled.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for row in range(len(cell_types)):
            for column in range(len(arm_columns)):
                value = values.iloc[row, column]
                if np.isfinite(value):
                    axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7,
                              color="white" if scaled.iloc[row, column] > 0.6 else "black")
        axis.set_xticks(range(len(arm_columns)), [label for _, _, label in ARMS], fontsize=7.5)
        axis.set_title(model_name, fontsize=10, fontweight="bold")
        axis.set_facecolor("#eeeeee")
    axes[0].set_yticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], fontsize=8)
    colorbar = figure.colorbar(image, ax=axes, fraction=0.02, pad=0.02)
    colorbar.set_label("activation, scaled to each model's largest value", fontsize=8)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_agreement(pooled_tables, file_path):
    """Spearman correlation of pooled activation between every pair of models (cells with a value in both)."""
    names = list(pooled_tables)
    matrix = np.ones((len(names), len(names)))
    for first in range(len(names)):
        for second in range(len(names)):
            a = pooled_tables[names[first]].stack().dropna()
            b = pooled_tables[names[second]].stack().dropna()
            both = a.index.intersection(b.index)
            matrix[first, second] = spearmanr(a[both], b[both])[0]
    figure, axis = plt.subplots(figsize=(4.6, 3.9))
    image = axis.imshow(matrix, cmap="Greens", vmin=0, vmax=1)
    for first in range(len(names)):
        for second in range(len(names)):
            axis.text(second, first, f"{matrix[first, second]:.2f}", ha="center", va="center", fontsize=9,
                      color="white" if matrix[first, second] > 0.7 else "black")
    axis.set_xticks(range(len(names)), names, fontsize=9, rotation=30, ha="right")
    axis.set_yticks(range(len(names)), names, fontsize=9)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Spearman correlation of activation", fontsize=8)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return pd.DataFrame(matrix, index=names, columns=names)


# ---------------- integration scores ----------------
def plot_integration_scores(file_path):
    scores = pd.read_csv(INTEGRATION_FOLDER / "integration_scores.csv").set_index("model")
    latent_scores = pd.read_csv(INTEGRATION_FOLDER / "latent_pca_after_correction_scores.csv")
    ppca = latent_scores[(latent_scores["model"] == "PPCA") & (latent_scores["correction"] == "before")].iloc[0]
    rows = {"PCA": scores.loc["PCA"], "pPCA": ppca, "scGen": scores.loc["scGen"], "scVI": scores.loc["scVI"],
            "DisCoVR z": scores.loc["DisCoVR z"]}
    metrics = [("species_mixing", "species mixing (iLISI)\nhigher = more mixed"),
               ("cell_type_purity", "cell-type purity (cLISI)\nhigher = better"),
               ("species_knn_accuracy", "species kNN accuracy\nlower = species better hidden")]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw=dict(wspace=0.35))
    for axis, (metric, title) in zip(axes, metrics):
        values = [float(rows[name][metric]) for name in rows]
        bars = axis.bar(list(rows), values, color=[MODEL_COLORS[name] for name in rows])
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center", fontsize=8)
        axis.set_ylim(0, 1.1 if metric != "species_mixing" else max(values) * 1.3)
        axis.set_title(title, fontsize=9)
        axis.tick_params(axis="x", labelsize=8, rotation=30)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return pd.DataFrame(rows).T[[metric for metric, _ in metrics]]


# ---------------- run ----------------
def run():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    latents = load_latents()
    print(f"{len(cells)} cells; models {list(latents)}")

    activations, pooled_tables = [], {}
    for model_name, latent in latents.items():
        table = activation_table(latent, cells).assign(model=model_name)
        activations.append(table)
        pooled_tables[model_name] = pooled_activation(table)
    pd.concat(activations).to_csv(OUTPUT_FOLDER / "activation_five_models.csv", index=False)
    plot_activation_heatmap(pooled_tables, OUTPUT_FOLDER / "activation_heatmap_five_models.png")
    agreement = plot_agreement(pooled_tables, OUTPUT_FOLDER / "activation_agreement_five_models.png")
    agreement.to_csv(OUTPUT_FOLDER / "activation_agreement_five_models.csv")
    print(agreement.round(2))

    integration = plot_integration_scores(OUTPUT_FOLDER / "integration_scores_five_models.png")
    integration.to_csv(OUTPUT_FOLDER / "integration_scores_five_models.csv")
    print(integration.round(3))

    tables = [factor_model.partition(latent, cells, model_name=model_name) for model_name, latent in latents.items()]
    factor_model.plot_partition(tables, file_path=OUTPUT_FOLDER / "factor_analysis_five_models.png")
    pd.concat(tables).to_csv(OUTPUT_FOLDER / "factor_analysis_five_models.csv", index=False)
    print(pd.concat(tables).pivot_table(index="model", columns="factor", values="added").round(3))


if __name__ == "__main__":
    run()
