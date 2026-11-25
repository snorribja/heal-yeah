"""Species-specific part of the injury response with Discover (Q3). Uses the saved models (no refitting).
1. Activation in the shared part z and in the species part w, per cell type and arm (heatmap).
2. Species-specific gene change: decode(z + shift_z, w + shift_w) - decode(z + shift_z, w), i.e. what the shift in w
   adds on top of the shared response, scored with the Hallmark gene sets (heatmap).
Run from src/milestone3/tests/; writes outputs/report_figures/discover_species_*.png and .csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append("../modules")
sys.path.append("../modules/draft")
import preprocess_data
import scGen
import injury_response
import gene_programs
import tendon

FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
ARMS = ["zebrafish regenerating", "mouse regenerating", "mouse scarring"]
NUMBER_OF_SETS = 12

cells = injury_response.load_cells(preprocess_data.ACCESSIONS)
models = tendon.load_models()
model = models["Discover"]
shared, specific = model.encode_all(cells)
cell_info = cells.obs.copy()

# 1. activation in z and in w
tables = {}
for part_name, latent in [("shared part z", shared), ("species part w", specific)]:
    activation = scGen.activation_table(latent, cell_info)
    activation["arm"] = activation["species"] + " " + activation["outcome"]
    activation.drop(columns=["shift", "spread"]).assign(part=part_name).to_csv(
        FIGURE_FOLDER / f"discover_species_activation_{part_name.split()[-1]}.csv", index=False)
    tables[part_name] = activation.groupby(["cell_type", "arm"])["activation"].mean().unstack().reindex(columns=ARMS)
cell_types = list(tables["shared part z"].mean(axis=1).sort_values(ascending=False).index)

colormap = plt.get_cmap("Blues").copy()
colormap.set_bad("#eeeeee")
largest = max(table.max().max() for table in tables.values())
figure, axes = plt.subplots(1, 2, figsize=(7.5, 5.2), sharey=True, gridspec_kw=dict(wspace=0.06))
for axis, (part_name, table) in zip(axes, tables.items()):
    table = table.reindex(cell_types)
    image = axis.imshow(np.ma.masked_invalid(table.values), cmap=colormap, vmin=0, vmax=largest, aspect="auto")
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            value = table.values[row, column]
            if not np.isnan(value):
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                          color="white" if value > 0.6 * largest else "black")
    axis.set_xticks(range(len(ARMS)), [arm.replace(" ", "\n", 1) for arm in ARMS], fontsize=8.5)
    axis.set_title(f"Discover, {part_name}", fontsize=10, fontweight="bold")
    axis.tick_params(length=0)
axes[0].set_yticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], fontsize=9)
colorbar = figure.colorbar(image, ax=axes, fraction=0.035, pad=0.03)
colorbar.set_label("activation after injury", fontsize=8.5)
figure.savefig(FIGURE_FOLDER / "discover_species_activation.png", dpi=200, bbox_inches="tight")
plt.close(figure)

# 2. species-specific gene change per group, scored with the Hallmark sets
groups = scGen.activation_table(shared, cell_info)[["species", "study", "outcome", "phase", "cell_type"]]
species_changes, shared_changes = [], []
for _, row in groups.iterrows():
    injured, uninjured = gene_programs.group_masks(cell_info, row["study"], row["outcome"], row["phase"], row["cell_type"])
    both = injured | uninjured
    shift_shared = scGen.injury_shift(shared[both], cell_info[both])
    shift_specific = scGen.injury_shift(specific[both], cell_info[both])
    before = gene_programs.decode_discover(model, shared[uninjured], specific[uninjured])
    shared_only = gene_programs.decode_discover(model, shared[uninjured] + shift_shared, specific[uninjured])
    both_parts = gene_programs.decode_discover(model, shared[uninjured] + shift_shared, specific[uninjured] + shift_specific)
    shared_changes.append((shared_only - before).mean(axis=0))
    species_changes.append((both_parts - shared_only).mean(axis=0))
sets = gene_programs.hallmark_sets()
genes = list(cells.var_names)
groups = groups.reset_index(drop=True)
groups["arm"] = groups["species"] + " " + groups["outcome"]
scores = {}
for name, changes in [("shared", shared_changes), ("species", species_changes)]:
    table = pd.concat([groups, gene_programs.set_scores(np.vstack(changes), genes, sets)], axis=1)
    table.to_csv(FIGURE_FOLDER / f"discover_species_set_scores_{name}.csv", index=False)
    set_names = [column for column in table.columns if column not in groups.columns]
    scores[name] = table.groupby(["cell_type", "arm"])[set_names].mean()

# heatmap of the species part for cell types measured in all three arms or in zebrafish and mouse regenerating
species_scores = scores["species"]
shown = [(cell_type, arm) for cell_type in cell_types for arm in ARMS if (cell_type, arm) in species_scores.index
         and (cell_type, "zebrafish regenerating") in species_scores.index and (cell_type, "mouse regenerating") in species_scores.index]
top_sets = list(species_scores.loc[shown].abs().mean().sort_values(ascending=False).index[:NUMBER_OF_SETS])
values = species_scores.loc[shown, top_sets].T
limit = np.nanpercentile(np.abs(values.values), 95)
figure, axis = plt.subplots(figsize=(1.0 + 0.55 * len(shown), 5.0))
image = axis.imshow(values.values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
axis.set_xticks(range(len(shown)), [f"{cell_type.replace('_', ' ')}\n{arm}" for cell_type, arm in shown], rotation=60, ha="right", fontsize=7.5)
axis.set_yticks(range(len(top_sets)), top_sets, fontsize=8.5)
for position in range(1, len(shown)):
    if shown[position][0] != shown[position - 1][0]:
        axis.axvline(position - 0.5, color="black", linewidth=1)
colorbar = figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
colorbar.set_label("gene set score of the species part\n(standard errors)", fontsize=8.5)
axis.set_title("Discover: gene programs added by the species part w after injury", fontsize=10, loc="left")
figure.savefig(FIGURE_FOLDER / "discover_species_gene_sets.png", dpi=200, bbox_inches="tight")
plt.close(figure)

print(tables["shared part z"].round(2))
print(tables["species part w"].round(2))
print(species_scores.loc[shown, top_sets].round(1).to_string())
