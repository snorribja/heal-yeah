"""Activation after injury on ALL cells (128,824), using the final latents of 2026-12-14. Run from src/final/tests/.

Nothing is refit. Reads outputs/latent_comparison_all_cells/latents/ (pPCA, scVI, scGen, DisCoVR z/w, conformal AE z/w)
and the cell labels in umap_coordinates.csv, with group, outcome and phase from data/preprocessed/design.csv.
Activation uses scGen.activation_table (same definition as before: injured minus uninjured sample means, divided by
the uninjured cell SD, root mean square over dimensions; at least 20 injured and 20 uninjured cells per group).

Writes outputs/activation_all_cells/:
    <model>/activation.csv                 per study, outcome, phase and cell type
    <model>/regenerating_vs_scarring.csv   mouse only
    <model>/zebrafish_vs_mouse_direction.csv  for the z spaces
    activation_pooled.csv                  mean per cell type and arm, every model
    activation_agreement.csv / .png        Spearman correlation between models
    activation_heatmap.png                 main models side by side
    zebrafish_vs_mouse_direction.png       DisCoVR z and conformal AE z
About 1 minute.
"""
import sys
sys.path.append("../modules")
sys.path.append("../modules/draft")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import preprocess_data
import scGen
import injury_response

LATENT_FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "latents"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "activation_all_cells"
ALL_MODELS = ["pPCA", "scVI", "scGen", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]
MAIN_MODELS = ["pPCA", "scVI", "scGen", "DisCoVR z", "conformal AE z"]     # shown in the heatmap
Z_MODELS = ["DisCoVR z", "conformal AE z"]                                  # shared spaces: zebrafish vs mouse direction
ARMS = [("zebrafish", "regenerating", "zebrafish regenerating"), ("mouse", "regenerating", "mouse regenerating"),
        ("mouse", "scarring", "mouse scarring")]
LINEAGES = {"stromal": ["fibroblast", "osteo_chondro"],
            "vascular": ["endothelial", "lymphatic_endothelial", "mural"],
            "immune / blood": ["macrophage", "neutrophil", "dendritic_cell", "t_nk_cell", "b_cell", "erythroid"],
            "epithelial": ["basal_keratinocyte", "suprabasal_keratinocyte"],
            "neural crest": ["schwann_neural", "pigment"],
            "muscle": ["cardiomyocyte"]}


def load_cells():
    """Cell labels in the same order as the saved latents."""
    cell_names = np.load(LATENT_FOLDER / "cell_names.npy", allow_pickle=True).astype(str)
    cells = pd.read_csv(preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "umap_coordinates.csv",
                        index_col=0, usecols=[0, 1, 2, 3, 4, 5]).loc[cell_names]
    cells["sample"] = [name.split("_")[0] for name in cells.index]
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").set_index("sample")
    for column in ["group", "outcome", "phase"]:
        cells[column] = cells["sample"].map(design[column])
    cells["injured"] = cells["injured"].astype(bool)
    return cells


def pooled_activation(table):
    """Mean activation per cell type and arm, over tissues and phases."""
    table = table.assign(arm=table["species"] + " " + table["outcome"])
    return table.groupby(["cell_type", "arm"])["activation"].mean().unstack().reindex(columns=[label for _, _, label in ARMS])


def heatmap_order(pooled_tables):
    """Cell types grouped by lineage; within a lineage, types seen in both species first, then by mean scaled activation."""
    scaled_mean = pd.concat([table / table.max().max() for table in pooled_tables.values()], axis=1).mean(axis=1)
    first_table = next(iter(pooled_tables.values()))
    in_both_species = first_table["zebrafish regenerating"].notna() & first_table.iloc[:, 1:].notna().any(axis=1)
    order, group_starts = [], []
    for lineage, members in LINEAGES.items():
        members = [name for name in members if name in scaled_mean.index]
        if not members:
            continue
        shared = sorted([name for name in members if in_both_species.get(name, False)], key=lambda name: -scaled_mean[name])
        single = sorted([name for name in members if not in_both_species.get(name, False)], key=lambda name: -scaled_mean[name])
        group_starts.append((lineage, len(order), len(members)))
        order += shared + single
    return order, group_starts


def plot_heatmap(pooled_tables, file_path, models=MAIN_MODELS,
                 title="Activation after injury on all 128,824 cells (final models), pooled over tissues and phases"):
    pooled_tables = {model_name: pooled_tables[model_name] for model_name in models}
    cell_types, group_starts = heatmap_order(pooled_tables)
    arm_labels = [label for _, _, label in ARMS]
    colormap = plt.get_cmap("Blues").copy()
    colormap.set_bad("#eeeeee")
    figure, axes = plt.subplots(1, len(models), figsize=(3.0 * len(models) + 1.0, 0.36 * len(cell_types) + 0.8),
                                sharey=True, gridspec_kw=dict(wspace=0.06))
    for axis, model_name in zip(axes, models):
        table = pooled_tables[model_name].reindex(cell_types)
        scaled = table / table.max().max()
        image = axis.imshow(np.ma.masked_invalid(scaled.values.astype(float)), cmap=colormap, vmin=0, vmax=1, aspect="auto")
        for row in range(table.shape[0]):
            for column in range(table.shape[1]):
                value = table.values[row, column]
                if np.isfinite(value):
                    axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                              color="white" if scaled.values[row, column] > 0.6 else "black")
        axis.set_xticks(range(len(arm_labels)), [label.replace(" ", "\n", 1) for label in arm_labels], fontsize=8.5)
        axis.set_title(model_name, fontsize=10, fontweight="bold")
        axis.tick_params(length=0)
        for _, start, _ in group_starts[1:]:
            axis.axhline(start - 0.5, color="black", linewidth=1.2)
    axes[0].set_yticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], fontsize=9)
    figure.canvas.draw()
    label_left = min(label.get_window_extent().x0 for label in axes[0].get_yticklabels())
    label_left_in_axis = axes[0].transAxes.inverted().transform((label_left, 0))[0]
    for lineage, start, size in group_starts:
        axes[0].text(label_left_in_axis - 0.08, start + (size - 1) / 2, lineage, transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=9, fontweight="bold")
        axes[0].plot([label_left_in_axis - 0.04] * 2, [start - 0.4, start + size - 0.6], transform=axes[0].get_yaxis_transform(),
                     color="black", linewidth=1, clip_on=False)
    colorbar = figure.colorbar(image, ax=axes, fraction=0.02, pad=0.015)
    colorbar.set_label("activation, scaled to each model's largest value", fontsize=8.5)
    if title:
        figure.suptitle(title, fontsize=10, x=0.45, y=1.0)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def agreement(pooled_tables):
    """Spearman correlation of pooled activation between every pair of models (cell type and arm pairs in both)."""
    names = list(pooled_tables)
    matrix = pd.DataFrame(1.0, index=names, columns=names)
    for first in names:
        for second in names:
            a = pooled_tables[first].stack().dropna()
            b = pooled_tables[second].stack().dropna()
            both = a.index.intersection(b.index)
            matrix.loc[first, second] = spearmanr(a[both], b[both])[0]
    return matrix


def plot_agreement(matrix, file_path):
    figure, axis = plt.subplots(figsize=(5.6, 4.8))
    image = axis.imshow(matrix.values, cmap="Greens", vmin=0, vmax=1)
    for first in range(len(matrix)):
        for second in range(len(matrix)):
            value = matrix.values[first, second]
            axis.text(second, first, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if value > 0.7 else "black")
    axis.set_xticks(range(len(matrix)), matrix.columns, fontsize=8.5, rotation=35, ha="right")
    axis.set_yticks(range(len(matrix)), matrix.index, fontsize=8.5)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Spearman correlation of activation", fontsize=8)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_directions(directions, file_path):
    figure, axes = plt.subplots(1, len(directions), figsize=(5.2 * len(directions), 4.4), sharey=True,
                                gridspec_kw=dict(wspace=0.08))
    for axis, (model_name, table) in zip(axes, directions.items()):
        x = np.arange(len(table))
        axis.bar(x - 0.2, table["cosine_with_mouse_regenerating"], width=0.4, color="#2f6fbf", label="mouse regenerating")
        axis.bar(x + 0.2, table["cosine_with_mouse_scarring"], width=0.4, color="#c8632b", label="mouse scarring")
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_xticks(x, [name.replace("_", " ") for name in table["cell_type"]], rotation=40, ha="right",
                        rotation_mode="anchor", fontsize=9)
        axis.set_title(model_name, fontsize=10, fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("cosine of zebrafish injury shift\nwith the mouse shift")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9,
                  title="zebrafish shift compared with", title_fontsize=9)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run():
    cells = load_cells()
    print(f"{len(cells)} cells")
    pooled_tables, directions, all_pooled = {}, {}, []
    for model_name in ALL_MODELS:
        folder = OUTPUT_FOLDER / model_name
        folder.mkdir(parents=True, exist_ok=True)
        latent = np.load(LATENT_FOLDER / f"{model_name}.npy").astype(np.float64)
        activations = scGen.activation_table(latent, cells)
        activations.drop(columns=["shift", "spread"]).to_csv(folder / "activation.csv", index=False)
        scGen.regenerating_vs_scarring(activations).to_csv(folder / "regenerating_vs_scarring.csv", index=False)
        if model_name in Z_MODELS:
            directions[model_name] = injury_response.zebrafish_vs_mouse_direction(activations)
            directions[model_name].to_csv(folder / "zebrafish_vs_mouse_direction.csv", index=False)
        pooled_tables[model_name] = pooled_activation(activations)
        all_pooled.append(pooled_tables[model_name].stack().rename("activation").reset_index().assign(model=model_name))
        print(f"{model_name}: {len(activations)} groups")
    pd.concat(all_pooled).to_csv(OUTPUT_FOLDER / "activation_pooled.csv", index=False)
    matrix = agreement(pooled_tables)
    matrix.to_csv(OUTPUT_FOLDER / "activation_agreement.csv")
    print(matrix.round(2))
    plot_agreement(matrix, OUTPUT_FOLDER / "activation_agreement.png")
    plot_heatmap(pooled_tables, OUTPUT_FOLDER / "activation_heatmap.png")
    plot_directions(directions, OUTPUT_FOLDER / "zebrafish_vs_mouse_direction.png")
    for model_name, table in directions.items():
        print(model_name)
        print(table.round(2).to_string(index=False))
    print("Saved to", OUTPUT_FOLDER)


if __name__ == "__main__":
    run()
