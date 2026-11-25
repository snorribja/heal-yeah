"""Report figure for the PCA section: regenerating vs scarring activation in mouse, per cell type and phase.
Run from src/milestone3/tests/; reads ../outputs/draft/injury_response/PCA/ and writes outputs/report_figures/."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

outputs = "../outputs"
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
REGENERATING_COLOR = "#2f6fbf"
SCARRING_COLOR = "#c8632b"
PHASE_ORDER = {"early": 0, "mid": 1, "late": 2}

table = pd.read_csv(f"{outputs}/draft/injury_response/PCA/regenerating_vs_scarring.csv")
table["phase_number"] = table["phase"].map(PHASE_ORDER)
table = table.sort_values(["cell_type", "phase_number"]).reset_index(drop=True)

# leave a gap between cell types so each group has room for its name
positions = []
position = 0
previous_cell_type = None
for cell_type in table["cell_type"]:
    if previous_cell_type is not None and cell_type != previous_cell_type:
        position += 1.3
    positions.append(position)
    position += 1
    previous_cell_type = cell_type
table["position"] = positions

figure, axis = plt.subplots(figsize=(11, 4.2))
for _, row in table.iterrows():
    axis.plot([row["position"]] * 2, [row["activation_regenerating"], row["activation_scarring"]], color="#bbbbbb", linewidth=2, zorder=1)
axis.scatter(table["position"], table["activation_regenerating"], color=REGENERATING_COLOR, s=45, zorder=2, label="regenerating")
axis.scatter(table["position"], table["activation_scarring"], color=SCARRING_COLOR, s=45, zorder=2, label="scarring")

axis.set_xticks(table["position"], table["phase"], fontsize=8.5)
for cell_type, group in table.groupby("cell_type"):
    middle = group["position"].mean()
    axis.text(middle, -0.1, cell_type.replace("_", "\n"), transform=axis.get_xaxis_transform(),
              ha="center", va="top", fontsize=9, fontweight="bold")
    if group["position"].min() > 0:
        axis.axvline(group["position"].min() - 1.15, color="#dddddd", linewidth=1)

axis.set_ylabel("PCA activation")
axis.set_ylim(0, 1.3)
axis.grid(axis="y", color="#eeeeee")
axis.set_axisbelow(True)
axis.set_title("PCA, mouse: activation after injury in regenerating vs scarring tissue", fontsize=10, loc="left")
axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
figure.savefig(FIGURE_FOLDER / "pca_regenerating_vs_scarring.png", dpi=200, bbox_inches="tight")


# Figure 2: pooled over heart, fin/digit and skin, one value per cell type and arm
ARMS = [("zebrafish", "regenerating", "zebrafish regenerating", "#2a9d55"),
        ("mouse", "regenerating", "mouse regenerating", "#2f6fbf"),
        ("mouse", "scarring", "mouse scarring", "#c8632b")]
TISSUE_OF_STUDY = {"GSE145980": "heart", "GSE153480": "heart",
                   "GSE137971": "fin / digit tip", "GSE135985": "fin / digit tip",
                   "GSE306419": "skin", "GSE155678": "skin"}
TISSUE_MARKERS = {"heart": "o", "fin / digit tip": "^", "skin": "s"}

activation = pd.read_csv(f"{outputs}/draft/injury_response/PCA/activation.csv")
activation["tissue"] = activation["study"].map(TISSUE_OF_STUDY)
pooled = activation.groupby(["cell_type", "species", "outcome"])["activation"].mean()
cell_types = sorted(activation["cell_type"].unique(), key=lambda name: -activation[activation["cell_type"] == name]["activation"].mean())

figure, axis = plt.subplots(figsize=(11, 4.2))
offsets = [-0.25, 0, 0.25]
for (species, outcome, label, color), offset in zip(ARMS, offsets):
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
axis.set_ylim(0, 1.85)
axis.set_ylabel("PCA activation")
axis.set_title("PCA activation after injury, pooled over heart, fin / digit tip and skin", fontsize=10, loc="left")

# one legend outside the plot on the right: bars = arm average, shapes = single study and phase
arm_handles = [plt.Line2D([], [], color=color, linewidth=3, label=label) for _, _, label, color in ARMS]
tissue_handles = [plt.Line2D([], [], marker=marker, linestyle="", color="#777777", label=tissue) for tissue, marker in TISSUE_MARKERS.items()]
spacer = plt.Line2D([], [], linestyle="", label=" ")
axis.legend(handles=arm_handles + [spacer] + tissue_handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9,
            title="bar = average of the arm\nshape = one study and phase", title_fontsize=9, alignment="left")
figure.savefig(FIGURE_FOLDER / "pca_pooled_activation.png", dpi=200, bbox_inches="tight")
