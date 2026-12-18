import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

TESTS_FOLDER = Path(__file__).resolve().parent
sys.path.append(str(TESTS_FOLDER))
sys.path.append(str(TESTS_FOLDER.parent / "modules"))
sys.path.append(str(TESTS_FOLDER.parent / "modules" / "draft"))
import preprocess_data
import discover
import scGen
import injury_response
import make_shared_regeneration_figures as shared
import make_shared_regeneration_by_tissue as by_tissue

RUNS = {
    "tissue": dict(condition_columns=["tissue_group"], covariate_columns=[],
                   label="Discover (tissue)"),
    "tissue_species_covariate": dict(condition_columns=["tissue_group"], covariate_columns=["species"],
                                     label="Discover (tissue, species covariate)"),
    "species_and_tissue": dict(condition_columns=["species", "tissue_group"], covariate_columns=[],
                               label="Discover (species + tissue)", patience=20),
}
SPECIES_LABEL = "Discover (species)"
TISSUE_GROUPS = {"heart": "heart", "fin": "appendage", "digit_tip": "appendage", "skin": "skin"}
MODEL_FOLDER = preprocess_data.REPOSITORY / "data" / "models" / "discover_conditions"
RESULTS = preprocess_data.RESULTS_FOLDER / "draft_full" / "shared_regeneration"
COMPARISON_FOLDER = RESULTS / "discover_runs"
PREDICTION_CELLS = 30000
SEED = 0


def add_tissue_group(adata):
    adata.obs["tissue_group"] = adata.obs["tissue"].astype(str).map(TISSUE_GROUPS)
    if adata.obs["tissue_group"].isna().any():
        raise ValueError(f"tissue without a group: {sorted(adata.obs['tissue'][adata.obs['tissue_group'].isna()].unique())}")
    return adata


def fit_run(name):
    path = MODEL_FOLDER / f"{name}.pt"
    if path.exists():
        print(f"{name}: loading {path}")
        return discover.Discover.load(path)
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
    cells = add_tissue_group(injury_response.load_cells(preprocess_data.ACCESSIONS))
    print(f"{name}: fitting on {cells.n_obs} cells")
    print(pd.crosstab(cells.obs["species"], cells.obs["tissue_group"]))
    start = time.time()
    settings = RUNS[name]
    discover.PATIENCE = settings.get("patience", 8)
    model = discover.Discover(settings["condition_columns"], settings["covariate_columns"]).fit(cells, seed=SEED)
    print(f"{name}: fitted in {(time.time() - start) / 60:.1f} min")
    model.save(path)
    model.history.to_csv(MODEL_FOLDER / f"{name}_history.csv", index=False)
    return model


def all_cells_latent(name, cell_info):
    path = shared.CACHE_FOLDER / f"latents_discover_{name}.npz"
    if path.exists():
        return np.load(path)["shared"]
    model = fit_run(name)
    cells = add_tissue_group(shared.load_all_cells())
    if list(cells.obs_names) != list(cell_info.index):
        raise ValueError("cells are not in the order of the shared cache")
    latent = model.embed(cells)
    np.savez_compressed(path, shared=latent)
    return latent


def figures_for_run(latent, cell_info, groups, folder, label):
    shared.OUTPUT_FOLDER = folder
    by_tissue.OUTPUT_FOLDER = folder / "by_tissue"
    shared.MODEL_LABEL = by_tissue.shared.MODEL_LABEL = label
    cosines, draw_table = shared.direction_cosines(latent, groups)
    shared.figure_b(cosines, draw_table)
    shared.figure_c(latent, groups)
    tissue_table, _ = by_tissue.make_all(latent, cell_info, groups)

    directions = injury_response.zebrafish_vs_mouse_direction(scGen.activation_table(latent, cell_info))
    directions.to_csv(folder / "zebrafish_vs_mouse_direction.csv", index=False)
    figure = injury_response.plot_direction(directions, folder / "zebrafish_vs_mouse_direction.png")
    figure.axes[0].set_title(f"{label} z: zebrafish injury shift vs\nmouse regenerating and scarring shifts",
                             loc="left", fontweight="bold", fontsize=9)
    scGen.save_figure(figure, folder / "zebrafish_vs_mouse_direction.png")
    plt.close("all")
    pairs = pd.read_csv(folder / "B_direction_cosine.csv")
    pairs = pairs[pairs["mouse_outcome"] == "regenerating minus scarring"]
    return pairs, tissue_table


def predictability(latent, cell_info):
    random = np.random.default_rng(SEED)
    rows = random.choice(len(cell_info), min(PREDICTION_CELLS, len(cell_info)), replace=False)
    tissue = cell_info["study"].map(STUDY_TISSUE).to_numpy()
    results = {}
    for name, labels in [("species", cell_info["species"].to_numpy()), ("tissue", tissue),
                         ("cell type", cell_info["cell_type"].astype(str).to_numpy())]:
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        results[name] = cross_val_score(classifier, latent[rows], labels[rows], cv=5, scoring="balanced_accuracy").mean()
    return results


STUDY_TISSUE = {"GSE145980": "heart", "GSE153480": "heart", "GSE137971": "appendage", "GSE135985": "appendage",
                "GSE306419": "skin", "GSE155678": "skin"}


def comparison_figures(pair_tables, tissue_tables, prediction_table):
    COMPARISON_FOLDER.mkdir(parents=True, exist_ok=True)
    labels = list(pair_tables)
    colors = ["#555555", "#2a9d55", "#2f6fbf", "#8c5fbf"]

    pairs = pd.concat([table.assign(run=label) for label, table in pair_tables.items()], ignore_index=True)
    pairs.to_csv(COMPARISON_FOLDER / "regenerating_minus_scarring_by_run.csv", index=False)
    pair_names = list(dict.fromkeys(pairs["mouse_arm"]))
    figure, axis = plt.subplots(figsize=(8, 4.5))
    offsets = np.linspace(-0.27, 0.27, len(labels))
    for offset, label, color in zip(offsets, labels, colors):
        part = pairs[pairs["run"] == label].set_index("mouse_arm").reindex(pair_names)
        y = np.arange(len(pair_names)) + offset
        axis.errorbar(part["cosine"], y, xerr=[part["cosine"] - part["ci_low"], part["ci_high"] - part["cosine"]],
                      fmt="D", color=color, markersize=5, capsize=2, label=label)
    axis.axvline(0, color="black", linewidth=0.6)
    axis.set_yticks(range(len(pair_names)), pair_names)
    axis.invert_yaxis()
    axis.set_xlabel("mean cosine difference over shared cell types\n(zebrafish vs regenerating arm minus zebrafish vs "
                    "scarring arm; > 0: zebrafish closer to regenerating)")
    axis.set_title("Zebrafish (fin, heart, skin pooled) vs the two arms of each mouse study, by Discover run\n"
                   "95% bootstrap CI over cells", fontsize=10, loc="left")
    figure.tight_layout()
    figure.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
    figure.savefig(COMPARISON_FOLDER / "regenerating_minus_scarring_by_run.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    tissues = pd.concat([table.assign(run=label) for label, table in tissue_tables.items()], ignore_index=True)
    tissues.to_csv(COMPARISON_FOLDER / "by_tissue_cosines_by_run.csv", index=False)
    comparisons = [name for name, _, _, _ in by_tissue.COMPARISONS]
    summary = (tissues[~tissues["low_count"].astype(bool)]
               .groupby(["run", "tissue", "comparison"])["cosine"].agg(["mean", "count"]).reset_index())
    summary.to_csv(COMPARISON_FOLDER / "by_tissue_mean_cosine_by_run.csv", index=False)
    tissue_names = list(by_tissue.TISSUES)
    figure, axes = plt.subplots(1, len(tissue_names), figsize=(4.2 * len(tissue_names), 4), sharey=True)
    width = 0.8 / len(labels)
    for axis, tissue in zip(axes, tissue_names):
        for index, (label, color) in enumerate(zip(labels, colors)):
            part = summary[(summary["run"] == label) & (summary["tissue"] == tissue)].set_index("comparison")
            part = part.reindex(comparisons)
            axis.bar(np.arange(len(comparisons)) - 0.4 + width * (index + 0.5), part["mean"], width, color=color,
                     label=label if tissue == tissue_names[0] else None)
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_xticks(range(len(comparisons)), [name.replace(" vs ", "\nvs\n") for name in comparisons], fontsize=8)
        axis.set_title(tissue, fontsize=10, loc="left")
        axis.set_ylim(-1, 1)
    axes[0].set_ylabel("mean cosine of injury shifts in z\n(over cell types, low-count left out)")
    figure.suptitle("One tissue at a time: zebrafish vs the matched mouse study, by Discover run", fontsize=11,
                    x=0.05, ha="left")
    figure.tight_layout()
    figure.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9)
    figure.savefig(COMPARISON_FOLDER / "by_tissue_mean_cosine_by_run.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    prediction_table.to_csv(COMPARISON_FOLDER / "predict_from_z.csv")
    figure, axis = plt.subplots(figsize=(7, 3.8))
    columns = list(prediction_table.columns)
    for index, (label, color) in enumerate(zip(labels, colors)):
        axis.bar(np.arange(len(columns)) - 0.4 + width * (index + 0.5), prediction_table.loc[label], width,
                 color=color, label=label)
    for position, chance in zip(range(len(columns)), [0.5, 1 / 3, None]):
        if chance:
            axis.hlines(chance, position - 0.45, position + 0.45, color="black", linestyle="--", linewidth=0.8)
    axis.set_xticks(range(len(columns)), columns)
    axis.set_ylabel("balanced accuracy (5-fold)")
    axis.set_ylim(0, 1)
    axis.set_title("How well can z still predict species, tissue and cell type?\n"
                   "(logistic regression; dashed line: chance)", fontsize=10, loc="left")
    figure.tight_layout()
    figure.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
    figure.savefig(COMPARISON_FOLDER / "predict_from_z.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    names = sys.argv[1:] or list(RUNS)
    latents, cell_info, _ = shared.load_cache()
    groups = shared.comparison_groups(cell_info)
    run_latents = {SPECIES_LABEL: latents["Discover"]}
    for name in names:
        run_latents[RUNS[name]["label"]] = all_cells_latent(name, cell_info)

    pair_tables, tissue_tables, predictions = {}, {}, {}
    for name in [None] + names:
        label = SPECIES_LABEL if name is None else RUNS[name]["label"]
        folder = RESULTS / ("discover_species_rerun" if name is None else f"discover_{name}")
        print("\n=====", label)
        pair_tables[label], tissue_tables[label] = figures_for_run(run_latents[label], cell_info, groups, folder, label)
        predictions[label] = predictability(run_latents[label], cell_info)
        print(predictions[label])
    prediction_table = pd.DataFrame(predictions).T
    comparison_figures(pair_tables, tissue_tables, prediction_table)
    pd.set_option("display.width", 250)
    print(prediction_table.round(3))
    print(pd.concat([table.assign(run=label) for label, table in pair_tables.items()])
          [["run", "mouse_arm", "cosine", "ci_low", "ci_high"]].round(3).to_string())
    print("wrote", COMPARISON_FOLDER)
