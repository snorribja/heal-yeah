"""Real-data version of the Discover activation figure: fibroblasts of both species in Discover's shared space z,
with the average injury shift of each arm (zebrafish regenerating, mouse regenerating, mouse scarring).
Uses the models saved in data/models/public_six_studies/ (no refitting).
Run from src/milestone3/tests/; writes outputs/report_figures/discover_shift_fibroblast.png and a small csv."""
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

CELL_TYPE = "fibroblast"
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
TISSUE_OF_STUDY = {"GSE145980": "heart", "GSE153480": "heart", "GSE137971": "fin / digit tip", "GSE135985": "fin / digit tip",
                   "GSE306419": "skin", "GSE155678": "skin"}
TISSUE_MARKERS = {"heart": "o", "fin / digit tip": "^", "skin": "s"}
ARMS = [("zebrafish", "regenerating", "zebrafish regenerating", "#2a9d55"),
        ("mouse", "regenerating", "mouse regenerating", "#2f6fbf"),
        ("mouse", "scarring", "mouse scarring", "#c8632b")]

# 1. cells and the saved Discover model, then every cell's position in z
cells = injury_response.load_cells(preprocess_data.ACCESSIONS)
models = tendon.load_models()
shared = models["Discover"].embed(cells)
cell_info = cells.obs.copy()

# 2. activation rows (with shift and spread vectors) for this cell type, the same way as step 5
activations = scGen.activation_table(shared, cell_info)
activations = activations[activations["cell_type"] == CELL_TYPE]

# 3. average scaled shift of each arm (shift / uninjured SD, averaged over studies and phases)
directions = {}
for species, outcome, label, _ in ARMS:
    rows = activations[(activations["species"] == species) & (activations["outcome"] == outcome)]
    directions[label] = injury_response.average_direction(rows)


def cosine(first, second):
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


cosine_regenerating = cosine(directions["zebrafish regenerating"], directions["mouse regenerating"])
cosine_scarring = cosine(directions["zebrafish regenerating"], directions["mouse scarring"])
activation_of_arm = {label: float(np.sqrt(np.mean(direction ** 2))) for label, direction in directions.items()}

# 4. a flat view: axis 1 along the zebrafish shift, axis 2 along the part of the mouse regenerating shift
#    at right angles to it, so the angle between these two arrows is shown exactly
axis_one = directions["zebrafish regenerating"] / np.linalg.norm(directions["zebrafish regenerating"])
rest = directions["mouse regenerating"] - (directions["mouse regenerating"] @ axis_one) * axis_one
axis_two = rest / np.linalg.norm(rest)
view = np.stack([axis_one, axis_two], axis=1)


def flat(points):
    return points @ view


# every cell is placed relative to its own study's uninjured average and scaled by that study's uninjured SD,
# the same scaling as the arrows
figure, axis = plt.subplots(figsize=(6.4, 5.4))
plotted_points = []
for species, outcome, label, color in ARMS:
    for _, row in activations[(activations["species"] == species) & (activations["outcome"] == outcome)].iterrows():
        is_injured = cell_info["injured"].astype(bool).to_numpy()
        injured = ((cell_info["study"] == row["study"]) & (cell_info["cell_type"] == CELL_TYPE)
                   & (cell_info["outcome"] == outcome) & (cell_info["phase"] == row["phase"])).to_numpy() & is_injured
        groups = cell_info["group"][injured].unique()
        uninjured = ((cell_info["study"] == row["study"]) & (cell_info["cell_type"] == CELL_TYPE)
                     & cell_info["group"].isin(groups)).to_numpy() & ~is_injured
        center = shared[uninjured].mean(axis=0)
        scaled_uninjured = flat((shared[uninjured] - center) / row["spread"])
        scaled_injured = flat((shared[injured] - center) / row["spread"])
        axis.scatter(*scaled_uninjured.T, s=2, color="#aaaaaa", alpha=0.15, linewidths=0, rasterized=True)
        plotted_points += [scaled_uninjured, scaled_injured]
        axis.scatter(*scaled_injured.T, s=2, color=color, alpha=0.2, linewidths=0, rasterized=True)
# the shift of each single study and phase (their average is the bold arrow)
for species, outcome, label, color in ARMS:
    for _, row in activations[(activations["species"] == species) & (activations["outcome"] == outcome)].iterrows():
        end = flat(row["shift"] / row["spread"])
        axis.plot([0, end[0]], [0, end[1]], color=color, linewidth=0.8, alpha=0.6)
        axis.scatter(*end, marker=TISSUE_MARKERS[TISSUE_OF_STUDY[row["study"]]], s=40, color=color, edgecolor="black",
                     linewidth=0.5, zorder=5)
for species, outcome, label, color in ARMS:
    end = flat(directions[label])
    axis.annotate("", xy=end, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.5, mutation_scale=16))
axis.scatter([0], [0], marker="X", s=110, color="#888888", edgecolor="black", zorder=4)

handles = [plt.Line2D([], [], color=color, linewidth=2.5, label=f"{label} (A = {activation_of_arm[label]:.2f})")
           for _, _, label, color in ARMS]
handles.append(plt.Line2D([], [], marker="o", linestyle="", color="#aaaaaa", label="uninjured cells"))
handles += [plt.Line2D([], [], marker=marker, linestyle="", color="white", markeredgecolor="black", label=f"one study and phase: {tissue}")
            for tissue, marker in TISSUE_MARKERS.items()]
axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
axis.text(1.04, 0.3, f"cos(zebrafish, mouse regenerating) = {cosine_regenerating:.2f}\n"
                      f"cos(zebrafish, mouse scarring) = {cosine_scarring:.2f}",
          transform=axis.transAxes, fontsize=9, va="top")
axis.axhline(0, color="#dddddd", linewidth=0.6, zorder=0)
axis.axvline(0, color="#dddddd", linewidth=0.6, zorder=0)
axis.set_xlabel("z along the zebrafish shift (uninjured SDs)")
axis.set_ylabel("z at right angles, toward the mouse\nregenerating shift (uninjured SDs)")
axis.set_title(f"Discover shared space z: {CELL_TYPE}s of both species", fontsize=10, loc="left")
# axis limits that hold 99% of the plotted cells and all three arrows
all_points = np.concatenate(plotted_points + [flat(direction)[None] for direction in directions.values()] + [flat(np.stack(activations["shift"]) / np.stack(activations["spread"]))])
low, high = np.percentile(all_points, 0.5, axis=0), np.percentile(all_points, 99.5, axis=0)
axis.set_xlim(low[0] - 0.5, high[0] + 0.5)
axis.set_ylim(low[1] - 0.5, high[1] + 0.5)
axis.set_aspect("equal")
figure.savefig(FIGURE_FOLDER / "discover_shift_fibroblast.png", dpi=200, bbox_inches="tight")

pd.DataFrame([dict(cell_type=CELL_TYPE, arm=label, activation=activation_of_arm[label]) for _, _, label, _ in ARMS]
             + [dict(cell_type=CELL_TYPE, arm="cosine zebrafish vs mouse regenerating", activation=cosine_regenerating),
                dict(cell_type=CELL_TYPE, arm="cosine zebrafish vs mouse scarring", activation=cosine_scarring)]
             ).to_csv(FIGURE_FOLDER / "discover_shift_fibroblast.csv", index=False)
print("cosines", cosine_regenerating, cosine_scarring, activation_of_arm)
