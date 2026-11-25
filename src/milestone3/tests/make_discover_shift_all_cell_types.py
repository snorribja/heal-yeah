"""Discover shared space z (simplified: cells and one average arrow per arm) for every cell type that has an injury shift in all three arms (zebrafish regenerating,
mouse regenerating, mouse scarring): the same plot as make_discover_shift_figure.py, one panel per cell type.
Uses the models saved in data/models/public_six_studies/ (no refitting).
Run from src/milestone3/tests/; writes outputs/report_figures/discover_shift_all_cell_types.png and a csv."""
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
import tendon

FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
CELLS_SHOWN = 400   # cells drawn per arm (and for uninjured), a random subset
random = np.random.default_rng(0)
ARMS = [("zebrafish", "regenerating", "zebrafish regenerating", "#2a9d55"),
        ("mouse", "regenerating", "mouse regenerating", "#2f6fbf"),
        ("mouse", "scarring", "mouse scarring", "#c8632b")]

# 1. cells and the saved Discover model, then every cell's position in z
cells = injury_response.load_cells(preprocess_data.ACCESSIONS)
models = tendon.load_models()
shared = models["Discover"].embed(cells)
cell_info = cells.obs.copy()
is_injured = cell_info["injured"].astype(bool).to_numpy()

# 2. activation rows for every cell type, and the cell types that have all three arms
all_activations = scGen.activation_table(shared, cell_info)
all_activations["arm"] = all_activations["species"] + " " + all_activations["outcome"]
arm_counts = all_activations.groupby("cell_type")["arm"].nunique()
cell_types = sorted(arm_counts[arm_counts == 3].index)
print("cell types with all three arms:", cell_types)


def cosine(first, second):
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


def draw_cell_type(axis, cell_type):
    activations = all_activations[all_activations["cell_type"] == cell_type]
    directions = {}
    for species, outcome, label, _ in ARMS:
        rows = activations[(activations["species"] == species) & (activations["outcome"] == outcome)]
        directions[label] = injury_response.average_direction(rows)
    cosine_regenerating = cosine(directions["zebrafish regenerating"], directions["mouse regenerating"])
    cosine_scarring = cosine(directions["zebrafish regenerating"], directions["mouse scarring"])
    activation_of_arm = {label: float(np.sqrt(np.mean(direction ** 2))) for label, direction in directions.items()}

    # flat view: axis 1 along the zebrafish shift, axis 2 along the part of the mouse regenerating shift at right angles
    axis_one = directions["zebrafish regenerating"] / np.linalg.norm(directions["zebrafish regenerating"])
    rest = directions["mouse regenerating"] - (directions["mouse regenerating"] @ axis_one) * axis_one
    view = np.stack([axis_one, rest / np.linalg.norm(rest)], axis=1)

    # cells: uninjured in gray, injured colored by arm (a random subset, so the plot stays readable)
    uninjured_points, injured_points = [], {label: [] for _, _, label, _ in ARMS}
    for species, outcome, label, color in ARMS:
        for _, row in activations[(activations["species"] == species) & (activations["outcome"] == outcome)].iterrows():
            injured = ((cell_info["study"] == row["study"]) & (cell_info["cell_type"] == cell_type)
                       & (cell_info["outcome"] == outcome) & (cell_info["phase"] == row["phase"])).to_numpy() & is_injured
            groups = cell_info["group"][injured].unique()
            uninjured = ((cell_info["study"] == row["study"]) & (cell_info["cell_type"] == cell_type)
                         & cell_info["group"].isin(groups)).to_numpy() & ~is_injured
            center = shared[uninjured].mean(axis=0)
            uninjured_points.append(((shared[uninjured] - center) / row["spread"]) @ view)
            injured_points[label].append(((shared[injured] - center) / row["spread"]) @ view)
    uninjured_points = np.concatenate(uninjured_points)
    shown = [uninjured_points[random.choice(len(uninjured_points), min(CELLS_SHOWN, len(uninjured_points)), replace=False)]]
    axis.scatter(*shown[0].T, s=4, color="#999999", alpha=0.25, linewidths=0, rasterized=True)
    for _, _, label, color in ARMS:
        points = np.concatenate(injured_points[label])
        points = points[random.choice(len(points), min(CELLS_SHOWN, len(points)), replace=False)]
        axis.scatter(*points.T, s=4, color=color, alpha=0.3, linewidths=0, rasterized=True)
        shown.append(points)
    # one arrow per arm: the average shift, as in the schematic
    for _, _, label, color in ARMS:
        end = directions[label] @ view
        axis.annotate("", xy=end, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.5, mutation_scale=16))
    shown = np.concatenate(shown + [(direction @ view)[None] for direction in directions.values()])
    low, high = np.percentile(shown, 2, axis=0), np.percentile(shown, 98, axis=0)
    axis.set_xlim(low[0] - 0.5, high[0] + 0.5)
    axis.set_ylim(low[1] - 0.5, high[1] + 0.5)
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(cell_type.replace("_", " "), fontsize=9, fontweight="bold", loc="left")
    axis.text(0.03, 0.03, f"cos, mouse regenerating = {cosine_regenerating:.2f}\ncos, mouse scarring = {cosine_scarring:.2f}",
              transform=axis.transAxes, fontsize=7, va="bottom", bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.9))
    return [dict(cell_type=cell_type, arm=label, activation=activation_of_arm[label]) for label in activation_of_arm] + [
        dict(cell_type=cell_type, arm="cosine zebrafish vs mouse regenerating", activation=cosine_regenerating),
        dict(cell_type=cell_type, arm="cosine zebrafish vs mouse scarring", activation=cosine_scarring)]


# all cell types in one row, about a quarter of a page high
figure, axes = plt.subplots(1, len(cell_types), figsize=(3.2 * len(cell_types), 3.4), squeeze=False,
                            gridspec_kw=dict(wspace=0.12))
axes = axes[0]
results = []
for axis, cell_type in zip(axes, cell_types):
    results += draw_cell_type(axis, cell_type)
    axis.set_xlabel("latent dimension 1", fontsize=8.5)
axes[0].set_ylabel("latent dimension 2", fontsize=8.5)

handles = [plt.Line2D([], [], color=color, linewidth=2.5, label=label) for _, _, label, color in ARMS]
handles.append(plt.Line2D([], [], marker="o", linestyle="", color="#999999", label="uninjured cells (both species)"))
figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.035), ncol=4, frameon=False, fontsize=8.5)
figure.savefig(FIGURE_FOLDER / "discover_shift_all_cell_types.png", dpi=200, bbox_inches="tight")
table = pd.DataFrame(results)
table.to_csv(FIGURE_FOLDER / "discover_shift_all_cell_types.csv", index=False)
print(table.round(3).to_string())
