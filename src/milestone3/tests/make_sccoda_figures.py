"""scCODA and tendon composition figures for the report, made from saved outputs.
Run from src/milestone3/tests/; figures go to outputs/report_figures/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

outputs = "../outputs"                    # run from src/milestone3/tests/
STUDY_NAMES = {"GSE145980": "zebrafish heart", "GSE137971": "zebrafish fin", "GSE306419": "zebrafish skin",
               "GSE153480": "mouse heart P1/P8", "GSE135985": "mouse digit tip", "GSE155678": "mouse skin wound"}
COMPARISON_NAMES = {"zebrafish_regenerating": "zebrafish regenerating", "mouse_regenerating": "mouse regenerating",
                    "mouse_scarring": "mouse scarring", "scarring_minus_regenerating": "mouse scarring minus regenerating",
                    "zebrafish_minus_mouse_regenerating": "zebrafish minus mouse (regenerating)"}
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
GROW, SHRINK, NEUTRAL = "#2f6fbf", "#c8632b", "#999999"


def nice(name):
    return name.replace("_", " ")


# 1. Pooled confident changes with their 89% intervals and how often they come back in the refits
stability = pd.read_csv(f"{outputs}/draft/sccoda_checks/stability.csv")
stability = stability.iloc[::-1].reset_index(drop=True)
figure, axis = plt.subplots(figsize=(8.5, 5))
for row, values in stability.iterrows():
    color = GROW if values["main_log2_change"] > 0 else SHRINK
    axis.plot([values["main_lower_89"], values["main_upper_89"]], [row, row], color=color, linewidth=2.5,
              solid_capstyle="round")
    axis.scatter(values["main_log2_change"], row, color=color, s=45, zorder=3, edgecolor="white")
    axis.text(3.55, row, f"{values['found_again']} of {values['refits']}", va="center", fontsize=9)
axis.axvline(0, color="black", linewidth=0.8)
axis.set_yticks(range(len(stability)),
                [f"{COMPARISON_NAMES[c]}: {nice(t)}" for c, t in zip(stability["comparison"], stability["cell_type"])],
                fontsize=9)
axis.set_xlim(-3.6, 3.4)
axis.set_xlabel("scCODA log2 change (89% interval)")
axis.text(3.55, len(stability) - 0.3, "found again\nin refits", fontsize=9, fontweight="bold", va="bottom")
axis.spines[["top", "right"]].set_visible(False)
axis.grid(axis="x", alpha=0.3)
figure.tight_layout()
figure.savefig(f"{FIGURE_FOLDER}/sccoda_pooled_stability.png", dpi=200, bbox_inches="tight")

# 2. Refit heatmap: every refit (2 other seeds, leave one study out) for the pooled changes above
refits = pd.read_csv(f"{outputs}/draft/sccoda_checks/refits.csv")
keys = list(zip(stability["comparison"], stability["cell_type"]))[::-1]
runs = ["seed 1", "seed 2"] + [f"without {study}" for study in STUDY_NAMES]
matrix = np.full((len(keys), len(runs)), np.nan)
confident = np.zeros_like(matrix, dtype=bool)
for i, (comparison, cell_type) in enumerate(keys):
    for j, run in enumerate(runs):
        match = refits[(refits["comparison"] == comparison) & (refits["cell_type"] == cell_type) & (refits["run"] == run)]
        if len(match):
            matrix[i, j] = match["sccoda_log2_change"].iloc[0]
            confident[i, j] = bool(match["confident"].iloc[0])
figure, axis = plt.subplots(figsize=(10, 5.2))
limit = np.nanmax(np.abs(matrix))
image = axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
for i in range(len(keys)):
    for j in range(len(runs)):
        if np.isnan(matrix[i, j]):
            axis.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="#666666")
        elif confident[i, j]:
            axis.text(j, i, "*", ha="center", va="center", fontsize=13, fontweight="bold")
axis.set_yticks(range(len(keys)), [f"{COMPARISON_NAMES[c]}: {nice(t)}" for c, t in keys], fontsize=8.5)
axis.set_xticks(range(len(runs)), [run if run.startswith("seed") else "without " + STUDY_NAMES[run.split()[-1]]
                                   for run in runs], rotation=40, ha="right", fontsize=8.5)
axis.set_title("* = confident in that refit; n/a = cell type not in the refit", fontsize=9.5)
colorbar = figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
colorbar.set_label("scCODA log2 change")
figure.tight_layout()
figure.savefig(f"{FIGURE_FOLDER}/sccoda_refits_heatmap.png", dpi=200, bbox_inches="tight")

# 3. Per-study confident changes with intervals
growth = pd.read_csv(f"{outputs}/cell_type_growth/growth_table.csv")
confident_rows = growth[growth["confident"]].copy()
credible_rows = growth[growth["credible_in_both_fits"] & ~growth["confident"]].copy()
shown = pd.concat([confident_rows.assign(kind="confident"), credible_rows.assign(kind="credible in both fits only")])
shown["label"] = [f"{STUDY_NAMES[a]} ({c}): {nice(t).replace('mouse only', 'mouse-only cluster')}" for a, c, t in zip(shown["accession"], shown["comparison"], shown["cell_type"])]
shown = shown.sort_values(["accession", "comparison", "sccoda_log2_change"]).reset_index(drop=True)
figure, axis = plt.subplots(figsize=(8.5, 0.38 * len(shown) + 1.2))
for row, values in shown.iterrows():
    color = GROW if values["sccoda_log2_change"] > 0 else SHRINK
    filled = values["kind"] == "confident"
    axis.plot([values["lower_89"], values["upper_89"]], [row, row], color=color, linewidth=2.2, alpha=1 if filled else 0.5)
    axis.scatter(values["sccoda_log2_change"], row, s=45, zorder=3, color=color if filled else "white", edgecolor=color,
                 linewidth=1.5)
axis.axvline(0, color="black", linewidth=0.8)
axis.set_yticks(range(len(shown)), shown["label"], fontsize=8.5)
axis.invert_yaxis()
axis.set_xlabel("scCODA log2 change (89% interval)")
axis.spines[["top", "right"]].set_visible(False)
axis.grid(axis="x", alpha=0.3)
handles = [plt.Line2D([], [], marker="o", color="#444444", markerfacecolor="#444444", linestyle="", label="confident"),
           plt.Line2D([], [], marker="o", color="#444444", markerfacecolor="white", linestyle="",
                      label="credible in both fits,\ninterval includes 0")]
axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8.5)
figure.tight_layout()
figure.savefig(f"{FIGURE_FOLDER}/sccoda_per_study_intervals.png", dpi=200, bbox_inches="tight")


# 4. Composition bars: average share of each cell type before and after injury, per study
# one fixed color per cell type, so a cell type has the same color in every composition figure
CELL_TYPE_COLORS = {"fibroblast": "#1f77b4", "endothelial": "#ff7f0e", "basal_keratinocyte": "#2ca02c",
                    "macrophage": "#d62728", "mural": "#9467bd", "suprabasal_keratinocyte": "#8c564b",
                    "t_nk_cell": "#e377c2", "neutrophil": "#7f7f7f", "cardiomyocyte": "#bcbd22",
                    "erythroid": "#17becf", "schwann_neural": "#393b79", "dendritic_cell": "#e7ba52",
                    "other": "#dddddd"}


def composition_bars(table, group_columns, file_name, title):
    shares = table.div(table.sum(axis=0), axis=1) * 100
    keep = [cell_type for cell_type in CELL_TYPE_COLORS if cell_type in shares.index]
    shares = pd.concat([shares.loc[keep], shares.drop(index=keep).sum(axis=0).to_frame("other").T])
    shares = shares[shares.max(axis=1) >= 1]           # leave out cell types that never reach 1% in a bar
    colors = [CELL_TYPE_COLORS[cell_type] for cell_type in shares.index]
    figure, axis = plt.subplots(figsize=(max(7, 0.62 * shares.shape[1] + 3), 4.6))
    bottom = np.zeros(shares.shape[1])
    for (cell_type, values), color in zip(shares.iterrows(), colors):
        axis.bar(range(shares.shape[1]), values, bottom=bottom, color=color, width=0.8, label=nice(cell_type),
                 edgecolor="white", linewidth=0.6)
        bottom += values.to_numpy()
    axis.set_xticks(range(shares.shape[1]), group_columns, rotation=45, ha="right", fontsize=8.5)
    axis.set_ylabel("percent of cells")
    axis.set_ylim(0, 100)
    axis.set_title(title, fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5, reverse=True)
    figure.tight_layout()
    figure.savefig(f"{FIGURE_FOLDER}/{file_name}", dpi=200, bbox_inches="tight")


raw = pd.read_csv(f"{outputs}/cell_type_growth/raw_change.csv")
columns, labels = [], []
for accession in STUDY_NAMES:
    study = raw[raw["accession"] == accession]
    columns.append(study.drop_duplicates("cell_type").set_index("cell_type")["percent_uninjured"].rename(f"{accession} uninjured"))
    labels.append(f"{STUDY_NAMES[accession]}: uninjured")
    for comparison in ["regenerating", "scarring"]:
        rows = study[study["comparison"] == comparison]
        if len(rows):
            columns.append(rows.set_index("cell_type")["percent_injured"].rename(f"{accession} {comparison}"))
            labels.append(f"{STUDY_NAMES[accession]}: {comparison}")
public_table = pd.concat(columns, axis=1).fillna(0)
composition_bars(public_table, labels, "sccoda_composition_public.png",
                 "Average cell-type share before and after injury (raw percentages, all injured phases)")

tendon = pd.read_csv(f"{outputs}/draft/tendon/cells_per_type_and_sample.csv", index_col=0)
composition_bars(tendon, list(tendon.columns), "tendon_composition.png",
                 "Tendon cell-type share per sample (one library each; draft QC; adult uninjured left out, 104 cells)")
print(public_table.round(1).loc[["macrophage", "neutrophil", "endothelial"]])


# 5. Raw vs scCODA change per study, laid out wide: studies as rows, cell types as columns, raw above scCODA
COLUMNS = [("GSE145980", "regenerating", "zebrafish heart"), ("GSE137971", "regenerating", "zebrafish fin"),
           ("GSE306419", "regenerating", "zebrafish skin"), ("GSE153480", "regenerating", "mouse heart P1"),
           ("GSE135985", "regenerating", "mouse digit distal"), ("GSE155678", "regenerating", "mouse skin wound centre"),
           ("GSE153480", "scarring", "mouse heart P8"), ("GSE135985", "scarring", "mouse digit proximal"),
           ("GSE155678", "scarring", "mouse skin edge + small wound")]
cell_types = sorted(growth["cell_type"].unique())
raw_values = np.full((len(COLUMNS), len(cell_types)), np.nan)
model_values = np.full_like(raw_values, np.nan)
stars = np.zeros_like(raw_values, dtype=bool)
for row, (accession, comparison, _) in enumerate(COLUMNS):
    rows = growth[(growth["accession"] == accession) & (growth["comparison"] == comparison)].set_index("cell_type")
    for column, cell_type in enumerate(cell_types):
        if cell_type in rows.index:
            raw_values[row, column] = rows.loc[cell_type, "raw_log2_change"]
            model_values[row, column] = rows.loc[cell_type, "sccoda_log2_change"]
            stars[row, column] = bool(rows.loc[cell_type, "confident"])

colormap = plt.get_cmap("RdBu_r").copy()
colormap.set_bad("#e4e4e8")
figure, axes = plt.subplots(2, 1, figsize=(14, 6.4), sharex=True, gridspec_kw=dict(hspace=0.15))
for axis, values, title in [(axes[0], raw_values, "Raw change of the share (log2, no model)"),
                            (axes[1], model_values, "scCODA log2 change (★ = confident)")]:
    image = axis.imshow(np.ma.masked_invalid(values), cmap=colormap, vmin=-4, vmax=4, aspect="auto")
    axis.set_yticks(range(len(COLUMNS)), [label for _, _, label in COLUMNS], fontsize=8.5)
    axis.axhline(2.5, color="white", linewidth=2.5)     # zebrafish | mouse regenerating
    axis.axhline(5.5, color="white", linewidth=2.5)     # mouse regenerating | mouse scarring
    axis.set_title(title, fontsize=10, loc="left")
    for group_row, group_name in [(1, "zebrafish\nregenerating"), (4, "mouse\nregenerating"), (7, "mouse\nscarring")]:
        axis.text(len(cell_types) - 0.3, group_row, group_name, va="center", ha="left", fontsize=8, fontweight="bold")
for row, column in zip(*np.nonzero(stars)):
    axes[1].text(column, row, "★", ha="center", va="center", fontsize=9)
axes[1].set_xticks(range(len(cell_types)), [nice(name) for name in cell_types], rotation=60, ha="right", fontsize=8.5)
colorbar = figure.colorbar(image, ax=axes, orientation="vertical", fraction=0.02, pad=0.11, aspect=30)
colorbar.set_label("log2 change, injured vs uninjured\n(colors stop at ±4; gray = cell type not in that study)")
figure.savefig(FIGURE_FOLDER / "sccoda_raw_vs_model_wide.png", dpi=200, bbox_inches="tight")


# 6. Pooled scCODA (heart, fin / digit tip and skin together), one panel per arm
pooled = pd.read_csv(f"{outputs}/cell_type_growth/pooled/pooled_conditions.csv")
study_vs_pooled = pd.read_csv(f"{outputs}/cell_type_growth/pooled/study_vs_pooled.csv")
ARMS = [("zebrafish_regenerating", "Zebrafish regenerating", "#2a9d55"),
        ("mouse_regenerating", "Mouse regenerating", "#2f6fbf"),
        ("mouse_scarring", "Mouse scarring", "#c8632b")]
TISSUE_MARKERS = {"heart": "o", "fin": "^", "digit_tip": "^", "skin": "s"}

# row order: cell types whose pooled change is not zero in at least one arm go on top, sorted by the size of
# the zebrafish change (then the largest mouse change); the unchanged cell types follow in alphabetical order
arms_only = pooled[pooled["comparison"].isin([comparison for comparison, _, _ in ARMS])]
change_table = arms_only.pivot(index="cell_type", columns="comparison", values="sccoda_log2_change").abs()
change_table["largest_change"] = change_table.max(axis=1)
changed = change_table[change_table["largest_change"] > 0]
changed = changed.sort_values(["zebrafish_regenerating", "largest_change"], ascending=False)
unchanged = sorted(change_table.index[change_table["largest_change"] == 0])
cell_types = list(changed.index) + unchanged
row_of = {name: row for row, name in enumerate(cell_types)}

figure, axes = plt.subplots(1, 3, figsize=(11, 5.6), sharey=True, gridspec_kw=dict(wspace=0.08))
for axis, (comparison, title, color) in zip(axes, ARMS):
    arm = pooled[pooled["comparison"] == comparison]
    axis.axvline(0, color="#999999", linewidth=1)
    axis.axhline(len(changed) - 0.5, color="#bbbbbb", linewidth=0.8, linestyle="--")   # changed above, unchanged below
    for _, row in arm.iterrows():
        y = row_of[row["cell_type"]]
        axis.errorbar(row["sccoda_log2_change"], y,
                      xerr=[[row["sccoda_log2_change"] - row["lower_89"]], [row["upper_89"] - row["sccoda_log2_change"]]],
                      fmt="o", color=color, markersize=6, elinewidth=1, capsize=3, capthick=1, zorder=3)
    # single-study scCODA changes that are not zero, as faded shapes
    studies = study_vs_pooled[(study_vs_pooled["comparison"] == comparison) & (study_vs_pooled["sccoda_log2_change_study"] != 0)
                              & study_vs_pooled["cell_type"].isin(cell_types)]
    for _, row in studies.iterrows():
        axis.scatter(row["sccoda_log2_change_study"], row_of[row["cell_type"]] + 0.28, marker=TISSUE_MARKERS[row["tissue"]],
                     s=22, color=color, alpha=0.45, linewidths=0, zorder=2)
    axis.set_title(title, fontsize=10, fontweight="bold", color=color)
    axis.set_xlim(-3.6, 3.6)
    axis.grid(axis="x", color="#eeeeee")
    axis.set_axisbelow(True)
    axis.set_xlabel("scCODA log2 change\n(injured vs uninjured)", fontsize=9)
axes[0].set_yticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], fontsize=9)
axes[0].invert_yaxis()

legend_handles = [
    plt.Line2D([], [], marker="o", color="#555555", linewidth=2, label="pooled estimate with 89% interval"),
    plt.Line2D([], [], marker="o", linestyle="", color="#999999", alpha=0.6, label="single study: heart"),
    plt.Line2D([], [], marker="^", linestyle="", color="#999999", alpha=0.6, label="single study: fin / digit tip"),
    plt.Line2D([], [], marker="s", linestyle="", color="#999999", alpha=0.6, label="single study: skin"),
]
figure.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=8.5)
figure.savefig(FIGURE_FOLDER / "sccoda_pooled_three_tissues.png", dpi=200, bbox_inches="tight")
