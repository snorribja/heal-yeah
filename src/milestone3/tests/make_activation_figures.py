"""One activation figure per model (PCA, scGen, Discover), all drawn the same way: activation after injury per cell type,
pooled over heart, fin / digit tip and skin for each arm. Run from src/milestone3/tests/;
reads ../outputs/draft/injury_response/<model>/activation.csv and writes outputs/report_figures/activation_<model>.png."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

outputs = "../outputs"
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
MODELS = ["PCA", "scGen", "Discover"]
ARMS = [("zebrafish", "regenerating", "zebrafish regenerating", "#2a9d55"),
        ("mouse", "regenerating", "mouse regenerating", "#2f6fbf"),
        ("mouse", "scarring", "mouse scarring", "#c8632b")]
TISSUE_OF_STUDY = {"GSE145980": "heart", "GSE153480": "heart",
                   "GSE137971": "fin / digit tip", "GSE135985": "fin / digit tip",
                   "GSE306419": "skin", "GSE155678": "skin"}
TISSUE_MARKERS = {"heart": "o", "fin / digit tip": "^", "skin": "s"}
OFFSETS = [-0.25, 0, 0.25]

# the same cell-type order in every figure (most to least activated with PCA), so the three can be compared
pca_table = pd.read_csv(f"{outputs}/draft/injury_response/PCA/activation.csv")
cell_types = list(pca_table.groupby("cell_type")["activation"].mean().sort_values(ascending=False).index)


def plot_model(model_name):
    activation = pd.read_csv(f"{outputs}/draft/injury_response/{model_name}/activation.csv")
    activation = activation[activation["cell_type"].isin(cell_types)]
    activation["tissue"] = activation["study"].map(TISSUE_OF_STUDY)
    pooled = activation.groupby(["cell_type", "species", "outcome"])["activation"].mean()

    figure, axis = plt.subplots(figsize=(11, 4.2))
    for (species, outcome, label, color), offset in zip(ARMS, OFFSETS):
        arm_rows = activation[(activation["species"] == species) & (activation["outcome"] == outcome)]
        for tissue, marker in TISSUE_MARKERS.items():
            tissue_rows = arm_rows[arm_rows["tissue"] == tissue]
            x_values = [cell_types.index(name) + offset for name in tissue_rows["cell_type"]]
            axis.scatter(x_values, tissue_rows["activation"], marker=marker, s=18, color=color, alpha=0.35, linewidths=0)
        for column, cell_type in enumerate(cell_types):
            if (cell_type, species, outcome) in pooled.index:
                axis.hlines(pooled[(cell_type, species, outcome)], column + offset - 0.1, column + offset + 0.1, color=color, linewidth=3)
    for column in range(1, len(cell_types)):
        axis.axvline(column - 0.5, color="#eeeeee", linewidth=1)

    axis.set_xticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], rotation=40, ha="right", fontsize=9)
    axis.set_xlim(-0.6, len(cell_types) - 0.4)
    axis.set_ylim(0, activation["activation"].max() * 1.08)
    axis.set_ylabel(f"{model_name} activation")
    axis.set_title(f"{model_name}: activation after injury, pooled over heart, fin / digit tip and skin", fontsize=10, loc="left")

    arm_handles = [plt.Line2D([], [], color=color, linewidth=3, label=label) for _, _, label, color in ARMS]
    tissue_handles = [plt.Line2D([], [], marker=marker, linestyle="", color="#777777", label=tissue) for tissue, marker in TISSUE_MARKERS.items()]
    spacer = plt.Line2D([], [], linestyle="", label=" ")
    axis.legend(handles=arm_handles + [spacer] + tissue_handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    figure.savefig(FIGURE_FOLDER / f"activation_{model_name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


for model_name in MODELS:
    plot_model(model_name)


# All three models in one figure (stacked panels, same cell-type order, one legend)
figure, axes = plt.subplots(3, 1, figsize=(11, 6.2), sharex=True, gridspec_kw=dict(hspace=0.1))
for axis, model_name in zip(axes, MODELS):
    activation = pd.read_csv(f"{outputs}/draft/injury_response/{model_name}/activation.csv")
    activation = activation[activation["cell_type"].isin(cell_types)]
    activation["tissue"] = activation["study"].map(TISSUE_OF_STUDY)
    pooled = activation.groupby(["cell_type", "species", "outcome"])["activation"].mean()
    for (species, outcome, label, color), offset in zip(ARMS, OFFSETS):
        arm_rows = activation[(activation["species"] == species) & (activation["outcome"] == outcome)]
        for tissue, marker in TISSUE_MARKERS.items():
            tissue_rows = arm_rows[arm_rows["tissue"] == tissue]
            x_values = [cell_types.index(name) + offset for name in tissue_rows["cell_type"]]
            axis.scatter(x_values, tissue_rows["activation"], marker=marker, s=14, color=color, alpha=0.35, linewidths=0)
        for column, cell_type in enumerate(cell_types):
            if (cell_type, species, outcome) in pooled.index:
                axis.hlines(pooled[(cell_type, species, outcome)], column + offset - 0.1, column + offset + 0.1, color=color, linewidth=3)
    for column in range(1, len(cell_types)):
        axis.axvline(column - 0.5, color="#eeeeee", linewidth=1)
    axis.set_ylim(0, activation["activation"].max() * 1.1)
    axis.set_ylabel(f"{model_name}\nactivation", fontsize=10, fontweight="bold")
axes[-1].set_xticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], rotation=40, ha="right", fontsize=9)
axes[-1].set_xlim(-0.6, len(cell_types) - 0.4)
arm_handles = [plt.Line2D([], [], color=color, linewidth=3, label=label) for _, _, label, color in ARMS]
tissue_handles = [plt.Line2D([], [], marker=marker, linestyle="", color="#777777", label=tissue) for tissue, marker in TISSUE_MARKERS.items()]
figure.legend(handles=arm_handles + tissue_handles, loc="lower center", bbox_to_anchor=(0.5, 0.88), ncol=6, frameon=False, fontsize=9)
figure.savefig(FIGURE_FOLDER / "activation_all_models.png", dpi=200, bbox_inches="tight")
plt.close(figure)


# Heatmap: cell types x arms, one panel per model. Color = activation scaled to the model's largest arm average
# (so the three models can share one color bar); the number is the activation itself. Gray = not measured.
# Rows are grouped by lineage. Within a group: cell types seen in both species first, then single-species ones,
# each part sorted by mean scaled activation (highest first).
import numpy as np
arm_labels = [label for _, _, label, _ in ARMS]
LINEAGES = {"stromal": ["fibroblast", "osteo_chondro"],
            "vascular": ["endothelial", "lymphatic_endothelial", "mural"],
            "immune / blood": ["macrophage", "neutrophil", "dendritic_cell", "t_nk_cell", "b_cell", "erythroid"],
            "epithelial": ["basal_keratinocyte", "suprabasal_keratinocyte"],
            "neural crest": ["schwann_neural", "pigment"],
            "muscle": ["cardiomyocyte"]}


def draw_heatmap(activation_folder, output_name):
    tables = {}
    for model_name in MODELS:
        activation = pd.read_csv(f"{outputs}/{activation_folder}/{model_name}/activation.csv")
        activation["arm"] = activation["species"] + " " + activation["outcome"]
        tables[model_name] = activation.groupby(["cell_type", "arm"])["activation"].mean().unstack().reindex(columns=arm_labels)
    scaled_mean = pd.concat([table / table.max().max() for table in tables.values()], axis=1).mean(axis=1)

    any_table = tables[MODELS[0]]
    in_both_species = any_table["zebrafish regenerating"].notna() & any_table[arm_labels[1:]].notna().any(axis=1)
    heatmap_cell_types = []
    group_starts = []
    for lineage, members in LINEAGES.items():
        members = [name for name in members if name in scaled_mean.index]
        if not members:
            continue
        shared = sorted([name for name in members if in_both_species[name]], key=lambda name: -scaled_mean[name])
        single = sorted([name for name in members if not in_both_species[name]], key=lambda name: -scaled_mean[name])
        group_starts.append((lineage, len(heatmap_cell_types), len(members)))
        heatmap_cell_types += shared + single
    missing = set(scaled_mean.index) - set(heatmap_cell_types)
    assert not missing, f"cell types without a lineage: {missing}"

    colormap = plt.get_cmap("Blues").copy()
    colormap.set_bad("#eeeeee")
    figure, axes = plt.subplots(1, 3, figsize=(10, 0.36 * len(heatmap_cell_types) + 0.6), sharey=True, gridspec_kw=dict(wspace=0.06))
    for axis, model_name in zip(axes, MODELS):
        table = tables[model_name].reindex(heatmap_cell_types)
        scaled = table / table.max().max()
        image = axis.imshow(np.ma.masked_invalid(scaled.values), cmap=colormap, vmin=0, vmax=1, aspect="auto")
        for row in range(table.shape[0]):
            for column in range(table.shape[1]):
                value = table.values[row, column]
                if not np.isnan(value):
                    axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                              color="white" if scaled.values[row, column] > 0.6 else "black")
        axis.set_xticks(range(len(arm_labels)), [label.replace(" ", "\n", 1) for label in arm_labels], fontsize=8.5)
        axis.set_title(model_name, fontsize=10, fontweight="bold")
        axis.tick_params(length=0)
        for _, start, _ in group_starts[1:]:
            axis.axhline(start - 0.5, color="black", linewidth=1.2)
    axes[0].set_yticks(range(len(heatmap_cell_types)), [name.replace("_", " ") for name in heatmap_cell_types], fontsize=9)

    # lineage names to the left of the cell-type labels, centered on their group, with a bracket
    figure.canvas.draw()
    label_left = min(label.get_window_extent().x0 for label in axes[0].get_yticklabels())
    label_left_in_axis = axes[0].transAxes.inverted().transform((label_left, 0))[0]
    for lineage, start, size in group_starts:
        middle = start + (size - 1) / 2
        axes[0].text(label_left_in_axis - 0.05, middle, lineage, transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=9, fontweight="bold")
        axes[0].plot([label_left_in_axis - 0.02] * 2, [start - 0.4, start + size - 0.6], transform=axes[0].get_yaxis_transform(),
                     color="black", linewidth=1, clip_on=False)
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    colorbar.set_label("activation, scaled to each model's largest value", fontsize=8.5)
    figure.savefig(FIGURE_FOLDER / output_name, dpi=200, bbox_inches="tight")
    plt.close(figure)


draw_heatmap("draft/injury_response", "activation_heatmap.png")
draw_heatmap("draft_full/injury_response", "activation_heatmap_full.png")
# the same cached latents with the original cutoff (20 cells) and a lower one (5); see make_activation_min_cells.py
draw_heatmap("draft_full/injury_response_min_cells_20", "activation_heatmap_full_min_cells_20.png")
draw_heatmap("draft_full/injury_response_min_cells_5", "activation_heatmap_full_min_cells_5.png")
