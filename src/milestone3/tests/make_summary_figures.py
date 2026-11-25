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


# ---------------- Figure 3: abundance vs activation quadrants ----------------
def quadrant_name(log2_change, confident, activation, threshold):
    activated = activation >= threshold
    if not confident or log2_change == 0:
        return "activated only" if activated else "neither"
    if log2_change > 0:
        return "grows + activated" if activated else "grows only"
    return "shrinks + activated" if activated else "shrinks only"


def impact_table():
    """Per arm and cell type: scCODA log2 change, confident, activation A, uninjured share and impact = A x share.
    Reads overall_findings.csv (Figure 2) and the pooled scCODA table; nothing is refit."""
    findings = pd.read_csv(OUTPUT_FOLDER / "overall_findings.csv", index_col=0)
    pooled = pd.read_csv(scCODA.OUTPUT_FOLDER / "pooled" / "pooled_conditions.csv")
    share = pooled.set_index(["comparison", "cell_type"])["percent_uninjured"] / 100
    rows = []
    for arm in ARMS:
        threshold = findings[f"activation_{arm}"].median()
        for cell_type, values in findings.iterrows():
            activation, log2_change = values[f"activation_{arm}"], values[f"log2_change_{arm}"]
            if np.isnan(activation) or np.isnan(log2_change):
                continue
            confident = bool(values[f"confident_{arm}"])
            uninjured_share = share.get((arm, cell_type), np.nan)
            rows.append(dict(arm=arm, cell_type=cell_type, log2_change=log2_change, confident=confident,
                             activation=activation, activation_median_of_arm=threshold,
                             quadrant=quadrant_name(log2_change, confident, activation, threshold),
                             uninjured_share=uninjured_share, impact=activation * uninjured_share))
    return pd.DataFrame(rows)


def plot_quadrants(table, file_path):
    from adjustText import adjust_text
    x_limit = max(np.abs(table["log2_change"]).max(), 0.5) * 1.35
    y_low, y_high = table["activation"].min(), table["activation"].max()
    y_margin = (y_high - y_low) * 0.18
    figure, axes = plt.subplots(1, len(ARMS), figsize=(5 * len(ARMS), 5), sharex=True, sharey=True)
    for axis, arm in zip(axes, ARMS):
        rows = table[table["arm"] == arm]
        threshold = rows["activation_median_of_arm"].iloc[0]
        color = ARM_COLORS[arm]
        axis.axvline(0, color="#888888", linestyle="--", linewidth=0.8)
        axis.axhline(threshold, color="#888888", linestyle="--", linewidth=0.8)
        filled = rows[rows["confident"]]
        hollow = rows[~rows["confident"]]
        axis.scatter(filled["log2_change"], filled["activation"], s=55, color=color, edgecolor=color, zorder=3)
        axis.scatter(hollow["log2_change"], hollow["activation"], s=55, facecolor="white", edgecolor=color,
                     linewidth=1.5, zorder=3)
        axis.set_xlim(-x_limit, x_limit)
        axis.set_ylim(y_low - y_margin, y_high + y_margin)
        corner = dict(fontsize=7.5, color="#999999", transform=axis.transAxes)
        axis.text(0.98, 0.98, "grows + activated", ha="right", va="top", **corner)
        axis.text(0.98, 0.02, "grows only", ha="right", va="bottom", **corner)
        axis.text(0.02, 0.98, "shrinks + activated", ha="left", va="top", **corner)
        axis.text(0.02, 0.02, "shrinks only", ha="left", va="bottom", **corner)
        texts = [axis.text(x, y, nice(cell_type), fontsize=7.5)
                 for x, y, cell_type in zip(rows["log2_change"], rows["activation"], rows["cell_type"])]
        adjust_text(texts, x=rows["log2_change"].to_numpy(), y=rows["activation"].to_numpy(), ax=axis,
                    arrowprops=dict(arrowstyle="-", color="#bbbbbb", linewidth=0.5), expand=(1.3, 1.6))
        axis.set_title(ARM_LABELS[arm], fontweight="bold", fontsize=10, color=color)
        axis.set_xlabel("change in cell-type share (pooled scCODA, log2)", fontsize=8.5)
        axis.text(0.5, -0.2, f"dashed horizontal: median A of this arm ({threshold:.2f})", ha="center",
                  fontsize=7.5, color="#666666", transform=axis.transAxes)
    axes[0].set_ylabel("activation A after injury (PCA)", fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color="#555555", markersize=7, label="confident scCODA change"),
               plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="#555555",
                          markersize=7, label="not confident (mostly 0 = no credible change; off 0 = credible effect but its 89% interval includes 0)")]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9)
    figure.suptitle("Abundance vs activation per cell type. Zebrafish A comes from its own PCA, so each arm "
                    "uses its own median as the activation line", fontsize=10, fontweight="bold")
    figure.tight_layout()
    scGen.save_figure(figure, file_path)
    plt.close(figure)


if __name__ == "__main__" and "--quadrants" in sys.argv:
    # only the quadrant figure, from overall_findings.csv (no refits)
    impacts = impact_table()
    impacts.to_csv(OUTPUT_FOLDER / "impact_table.csv", index=False)
    print(impacts.round(2).to_string())
    plot_quadrants(impacts, OUTPUT_FOLDER / "abundance_vs_activation.png")
elif __name__ == "__main__":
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
