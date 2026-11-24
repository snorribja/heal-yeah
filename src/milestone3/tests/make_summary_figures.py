"""DRAFT summary figures for the report's conclusion, built from the PCA results. Run from src/milestone3/tests/.

Figure 1, outputs/draft/summary/pca_injury_arrows.png
    One panel per common cell type. PCA is fit on the cells of that type from both species (matched genes, the same
    cells as step 5), so the three arms share one space. Each arrow is the arm's average injury shift (injured minus
    uninjured, each study and phase divided by its uninjured cell SD, as in injury_response.average_direction),
    drawn from the uninjured centroid at (0, 0) and shown on PC1 and PC2. The cosines in each panel are computed in
    all 50 components, so they do not depend on the 2-D view.
Figure 2, outputs/draft/summary/overall_findings.png
    (a) pooled scCODA change in cell-type share per arm (outputs/cell_type_growth/pooled/), confident changes in
        colour, the rest grey;
    (b) PCA activation per cell type and arm (step 5 draft, outputs/draft/injury_response/PCA/activation.csv).
"""
import sys
sys.path.append("../modules")
sys.path.append("../modules/draft")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import preprocess_data
import scCODA
import scGen
import pca
import injury_response

NUMBER_OF_COMPONENTS = 50
NUMBER_OF_CELL_TYPES = 8
ARMS = ["zebrafish_regenerating", "mouse_regenerating", "mouse_scarring"]
ARM_LABELS = {"zebrafish_regenerating": "zebrafish regenerating", "mouse_regenerating": "mouse regenerating",
              "mouse_scarring": "mouse scarring"}
ARM_COLORS = {"zebrafish_regenerating": "#2a9d55", "mouse_regenerating": "#2f6fbf", "mouse_scarring": "#c8632b"}
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "draft" / "summary"


def nice(name):
    return name.replace("_", " ")


# ---------------- Figure 1: injury arrows per cell type ----------------
def arm_directions(adata, cell_type):
    """Average standardised injury shift of every arm for one cell type, in a PCA fit on that cell type."""
    cells = adata[(adata.obs["cell_type"] == cell_type).to_numpy()].copy()
    latent = pca.PCA(NUMBER_OF_COMPONENTS).fit(cells).embed(cells)
    activations = scGen.activation_table(latent, cells.obs)
    directions = {}
    if len(activations) == 0:
        return directions
    activations["arm"] = activations["species"] + "_" + activations["outcome"]
    for arm in ARMS:
        rows = activations[activations["arm"] == arm]
        if len(rows) > 0:
            directions[arm] = injury_response.average_direction(rows)
    return directions


def plot_arrows(adata, cell_types, file_path):
    columns = 4
    rows = int(np.ceil(len(cell_types) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.3 * columns, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, cell_type in zip(axes, cell_types):
        directions = arm_directions(adata, cell_type)
        reach = max([np.abs(direction[:2]).max() for direction in directions.values()] + [0.1]) * 1.25
        for arm, direction in directions.items():
            axis.annotate("", xy=(direction[0], direction[1]), xytext=(0, 0),
                          arrowprops=dict(arrowstyle="-|>", color=ARM_COLORS[arm], linewidth=2, mutation_scale=14))
        axis.scatter([0], [0], s=40, color="black", zorder=3)
        axis.axhline(0, color="#dddddd", linewidth=0.6, zorder=0)
        axis.axvline(0, color="#dddddd", linewidth=0.6, zorder=0)
        axis.set_xlim(-reach, reach)
        axis.set_ylim(-reach, reach)
        axis.set_aspect("equal")
        axis.tick_params(labelsize=7)
        axis.set_xlabel("PC1 shift (uninjured SD)", fontsize=7.5)
        axis.set_ylabel("PC2 shift (uninjured SD)", fontsize=7.5)
        axis.set_title(nice(cell_type), fontsize=9, fontweight="bold", loc="left")
        lines = []
        zebrafish = directions.get("zebrafish_regenerating")
        for arm, short in [("mouse_regenerating", "regen"), ("mouse_scarring", "scar")]:
            if zebrafish is not None and arm in directions:
                lines.append(f"cos(zf, mouse {short}) = {injury_response.cosine(zebrafish, directions[arm]):.2f}")
        missing = [ARM_LABELS[arm] for arm in ARMS if arm not in directions]
        if missing:
            lines.append("no data: " + ", ".join(missing))
        axis.text(0.02, 0.02, "\n".join(lines), transform=axis.transAxes, fontsize=6.5, va="bottom",
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
        print(f"{cell_type}: " + "; ".join(lines))
    for axis in axes[len(cell_types):]:
        axis.axis("off")
    handles = [plt.Line2D([], [], color=ARM_COLORS[arm], linewidth=2.5, label=ARM_LABELS[arm]) for arm in ARMS]
    handles.append(plt.Line2D([], [], color="black", marker="o", linestyle="", label="uninjured centroid"))
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9)
    figure.suptitle("Injury shift of each arm in PCA (one PCA per cell type, both species); "
                    "cosines use all 50 components", fontsize=10, fontweight="bold")
    figure.tight_layout()
    scGen.save_figure(figure, file_path)
    plt.close(figure)


# ---------------- Figure 2: growth and activation ----------------
def growth_table():
    pooled = pd.read_csv(scCODA.OUTPUT_FOLDER / "pooled" / "pooled_conditions.csv")
    pooled = pooled[pooled["comparison"].isin(ARMS)]
    change = pooled.pivot_table(index="cell_type", columns="comparison", values="sccoda_log2_change")
    confident = pooled.pivot_table(index="cell_type", columns="comparison", values="confident", aggfunc="max")
    return change.reindex(columns=ARMS), confident.reindex(columns=ARMS).fillna(False).astype(bool)


def activation_by_arm():
    activations = pd.read_csv(injury_response.OUTPUT_FOLDER / "PCA" / "activation.csv")
    activations["arm"] = activations["species"] + "_" + activations["outcome"]
    return activations.pivot_table(index="cell_type", columns="arm", values="activation", aggfunc="mean").reindex(columns=ARMS)


def plot_findings(file_path):
    change, confident = growth_table()
    activation = activation_by_arm()
    cell_types = activation.mean(axis=1).sort_values(ascending=False).index.tolist()   # most activated first
    cell_types += [cell_type for cell_type in change.index if cell_type not in cell_types and confident.loc[cell_type].any()]
    change = change.reindex(cell_types)
    confident = confident.reindex(cell_types).fillna(False).astype(bool)
    activation = activation.reindex(cell_types)

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 0.36 * len(cell_types) + 2.4),
                                         gridspec_kw=dict(wspace=0.9))
    labels = [ARM_LABELS[arm].replace(" ", "\n") for arm in ARMS]

    # (a) growth: confident changes coloured, the rest grey
    limit = max(np.nanmax(np.abs(change.to_numpy())), 0.5)
    shown = change.where(confident)
    image = left.imshow(shown.to_numpy(dtype=float), cmap="RdBu_r", norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for row in range(len(cell_types)):
        for column in range(len(ARMS)):
            value = change.iloc[row, column]
            if np.isnan(value):
                left.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, facecolor="white", edgecolor="#bbbbbb", hatch="///", linewidth=0))
            elif not confident.iloc[row, column]:
                left.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, color="#e6e6e6"))
            else:
                left.text(column, row, f"{value:+.1f}", ha="center", va="center", fontsize=7.5, fontweight="bold")
    left.set_xticks(range(len(ARMS)), labels, fontsize=8)
    left.set_yticks(range(len(cell_types)), [nice(cell_type) for cell_type in cell_types], fontsize=8)
    left.set_title("a  Change in cell-type share (pooled scCODA)\n   grey = not confident", loc="left",
                   fontweight="bold", fontsize=9)
    figure.colorbar(image, ax=left, fraction=0.08, pad=0.04, label="log2 change (confident only)")

    # (b) PCA activation
    image = right.imshow(activation.to_numpy(dtype=float), cmap="viridis", aspect="auto")
    for row in range(len(cell_types)):
        for column in range(len(ARMS)):
            value = activation.iloc[row, column]
            if np.isnan(value):
                right.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, facecolor="white", edgecolor="#bbbbbb", hatch="///", linewidth=0))
            else:
                right.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7,
                           color="white" if value < np.nanmean(activation.to_numpy()) else "black")
    right.set_xticks(range(len(ARMS)), labels, fontsize=8)
    right.set_yticks(range(len(cell_types)), [nice(cell_type) for cell_type in cell_types], fontsize=8)
    right.set_title("b  Activation after injury (PCA)\n   hatched = no data", loc="left", fontweight="bold", fontsize=9)
    figure.colorbar(image, ax=right, fraction=0.08, pad=0.04, label="activation A (mean over studies, phases)")
    scGen.save_figure(figure, file_path)
    plt.close(figure)
    summary = pd.concat([change.add_prefix("log2_change_"), confident.add_prefix("confident_"),
                         activation.add_prefix("activation_")], axis=1)
    summary.to_csv(OUTPUT_FOLDER / "overall_findings.csv")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    plot_findings(OUTPUT_FOLDER / "overall_findings.png")
    adata = injury_response.load_cells(preprocess_data.ACCESSIONS)
    species_counts = adata.obs.groupby(["cell_type", "species"], observed=True).size().unstack(fill_value=0)
    in_both = species_counts[(species_counts > 0).all(axis=1)]
    in_both = in_both[~in_both.index.str.contains("_only|unassigned")]
    cell_types = in_both.sum(axis=1).sort_values(ascending=False).index[:NUMBER_OF_CELL_TYPES].tolist()
    print("cell types:", cell_types)
    plot_arrows(adata, cell_types, OUTPUT_FOLDER / "pca_injury_arrows.png")
    print("Saved to", OUTPUT_FOLDER)
