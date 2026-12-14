"""Discover latent injury shifts, one tissue at a time (instead of pooling the three zebrafish studies).

For each tissue, one zebrafish study is compared with the regenerating and the scarring arm of one mouse study:
    heart      zebrafish heart (GSE145980)  vs  mouse P1 (regenerating) and P8 (scarring), GSE153480
    appendage  zebrafish fin (GSE137971)    vs  mouse digit tip distal (regenerating) and proximal (scarring), GSE135985
    skin       zebrafish skin (GSE306419)   vs  mouse large-wound centre (regenerating) and wound edge (scarring), GSE155678

Figures per tissue (PNG + CSV):
    <tissue>_latent_arrows.png  cells as faint dots on 2 latent directions (PCA of the three shift vectors) with one
                                arrow per arm from the uninjured mean to the injured mean, one panel per cell type
    <tissue>_cosine_bars.png    cosine(zebrafish, mouse regenerating), cosine(zebrafish, mouse scarring) and
                                cosine(mouse regenerating, mouse scarring) per cell type, 95% bootstrap CI over cells
and all_tissues_cosine_bars.png with the three tissues side by side.

Uses the cached Discover latents in data/cache/shared_regeneration/ (written by make_shared_regeneration_figures.py);
nothing is refitted. Shifts are computed exactly as in figure B there: (injured - uninjured mean, samples weighted
equally) / uninjured cell SD, averaged over the injury phases of an arm.

Cell types: a cell type is shown for a tissue only if it is present in every condition (zebrafish uninjured and
injured, mouse regenerating uninjured and injured, mouse scarring uninjured and injured) with at least
MIN_CELLS_PER_CONDITION cells in at least one injury phase. Cell types with fewer than LOW_COUNT cells in any
condition are drawn lighter and hatched ("low count"). <tissue>_cell_types.csv lists which cell types were
included or dropped, and why.

Note: digit distal/proximal (GSE135985) and skin centre/edge (GSE155678) share their uninjured controls, so the
mouse regenerating vs scarring cosine is pushed up there by the shared baseline. P1 and P8 hearts have their own.

Run from anywhere: python src/milestone3/tests/make_shared_regeneration_by_tissue.py
Writes to outputs/draft_full/shared_regeneration/by_tissue/.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent))
import make_shared_regeneration_figures as shared

OUTPUT_FOLDER = shared.OUTPUT_FOLDER / "by_tissue"
CELLS_SHOWN = 400     # cells drawn per arm (and for uninjured) in each panel, a random subset
PANELS_PER_ROW = 4
MIN_CELLS_PER_CONDITION = 10   # lowered from 20 so more cell types qualify
LOW_COUNT = 50                 # below this many cells in any condition, a cell type is flagged "low count"
shared.MIN_CELLS = MIN_CELLS_PER_CONDITION
random = np.random.default_rng(shared.SEED)

# tissue: (zebrafish study, mouse study, uninjured controls shared by the two mouse arms?, mouse arm names)
TISSUES = {
    "heart": dict(zebrafish_study="GSE145980", mouse_study="GSE153480", shared_controls=False,
                  zebrafish_name="zebrafish heart", regenerating_name="mouse P1 heart", scarring_name="mouse P8 heart"),
    "appendage": dict(zebrafish_study="GSE137971", mouse_study="GSE135985", shared_controls=True,
                      zebrafish_name="zebrafish fin", regenerating_name="mouse digit tip distal",
                      scarring_name="mouse digit tip proximal"),
    "skin": dict(zebrafish_study="GSE306419", mouse_study="GSE155678", shared_controls=True,
                 zebrafish_name="zebrafish skin", regenerating_name="mouse large-wound centre",
                 scarring_name="mouse wound edge"),
}
# (arm key, species study key, outcome, color)
ARMS = [("zebrafish", "zebrafish_study", "regenerating", shared.ZEBRAFISH_COLOR),
        ("mouse regenerating", "mouse_study", "regenerating", shared.REGENERATING_COLOR),
        ("mouse scarring", "mouse_study", "scarring", shared.SCARRING_COLOR)]
COMPARISONS = [("zebrafish vs mouse regenerating", "zebrafish", "mouse regenerating", shared.REGENERATING_COLOR),
               ("zebrafish vs mouse scarring", "zebrafish", "mouse scarring", shared.SCARRING_COLOR),
               ("mouse regenerating vs mouse scarring", "mouse regenerating", "mouse scarring", "#888888")]
SHARED_CONTROLS_NOTE = ("digit distal/proximal and skin centre/edge share uninjured controls, so their "
                        "mouse regenerating vs scarring cosine is pushed up by the shared baseline")


def bottom_of_drawing(figure):
    """Figure-fraction y of the lowest drawn element (tick labels, panel text), so a legend can go below it."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    lowest = min(axis.get_tightbbox(renderer).y0 for axis in figure.axes if axis.get_visible())
    return lowest / figure.bbox.height - 0.01


def arm_groups(groups, tissue, arm):
    """The comparison groups (one per injury phase) of one arm of a tissue, keyed by cell type."""
    _, study_key, outcome, _ = arm
    study = TISSUES[tissue][study_key]
    by_cell_type = {}
    for index, group in enumerate(groups):
        if group["study"] == study and group["outcome"] == outcome:
            by_cell_type.setdefault(group["cell_type"], []).append(index)
    return by_cell_type


def cell_counts(groups, members, cell_type):
    """Injured and uninjured cells used for each arm of one cell type (summed over the injury phases used)."""
    counts = {}
    for arm_name, _, _, _ in ARMS:
        chosen = [groups[index] for index in members[arm_name][cell_type]]
        counts[arm_name + " injured"] = int(sum(len(rows) for group in chosen for rows in group["injured_rows"]))
        counts[arm_name + " uninjured"] = len({row for group in chosen for rows in group["uninjured_rows"]
                                               for row in rows})
    return counts


def cell_type_inclusion(cell_info, members, tissue):
    """One row per cell type seen in this tissue's two studies: included, or dropped and why."""
    names = TISSUES[tissue]
    rows = []
    studies = cell_info["study"].isin([names["zebrafish_study"], names["mouse_study"]])
    for cell_type in sorted(cell_info.loc[studies, "cell_type"].unique()):
        if not shared.is_real_cell_type(cell_type):
            continue
        row = dict(tissue=tissue, cell_type=cell_type)
        reasons = []
        for arm_name, study_key, outcome, _ in ARMS:
            in_study = (cell_info["study"] == names[study_key]) & (cell_info["cell_type"] == cell_type)
            injured = int((in_study & cell_info["injured"] & (cell_info["outcome"] == outcome)).sum())
            uninjured = int((in_study & ~cell_info["injured"]).sum())
            row[arm_name + " injured (all cells)"] = injured
            row[arm_name + " uninjured (all cells)"] = uninjured
            if cell_type in members[arm_name]:
                continue
            if injured == 0 or uninjured == 0:
                missing = [kind for kind, count in [("injured", injured), ("uninjured", uninjured)] if count == 0]
                reasons.append(f"no {' or '.join(missing)} cells in {arm_name}")
            else:
                reasons.append(f"{arm_name}: fewer than {MIN_CELLS_PER_CONDITION} injured or uninjured cells in "
                               f"every injury phase ({injured} injured, {uninjured} uninjured in total)")
        row["included"] = not reasons
        row["reason dropped"] = "; ".join(reasons)
        rows.append(row)
    return pd.DataFrame(rows)


def tissue_cosines(latent, groups, tissue):
    """Per cell type present in all three arms: the three arm directions, the three cosines and bootstrap CIs."""
    members = {arm[0]: arm_groups(groups, tissue, arm) for arm in ARMS}
    cell_types = sorted(set.intersection(*[set(by_cell_type) for by_cell_type in members.values()]))
    used = sorted({index for by_cell_type in members.values() for cell_type in cell_types
                   for index in by_cell_type[cell_type]})
    observed = {index: shared.scaled_shift(latent, groups[index]) for index in used}
    draws = [{index: shared.scaled_shift(latent, groups[index], resample=True) for index in used}
             for _ in range(shared.BOOTSTRAP_CELLS)]

    def direction(shifts, arm_name, cell_type):
        return np.mean([shifts[index] for index in members[arm_name][cell_type]], axis=0)

    rows, directions = [], {}
    for cell_type in cell_types:
        directions[cell_type] = {arm_name: direction(observed, arm_name, cell_type) for arm_name, _, _, _ in ARMS}
        counts = cell_counts(groups, members, cell_type)
        low_count = min(counts.values()) < LOW_COUNT
        for comparison, first, second, _ in COMPARISONS:
            values = [shared.cosine(direction(draw, first, cell_type), direction(draw, second, cell_type))
                      for draw in draws]
            low, high = shared.interval(values)
            rows.append(dict(tissue=tissue, cell_type=cell_type, comparison=comparison,
                             cosine=shared.cosine(directions[cell_type][first], directions[cell_type][second]),
                             ci_low=low, ci_high=high, low_count=low_count, **counts,
                             mouse_arms_share_uninjured_controls=TISSUES[tissue]["shared_controls"]))
    return pd.DataFrame(rows), directions, members


def draw_arrows_panel(axis, latent, groups, members, directions, cell_type, table):
    """Cells of one cell type on the two main directions of its three shift vectors, plus one arrow per arm."""
    directions = directions[cell_type]
    shift_matrix = np.stack([directions[arm_name] for arm_name, _, _, _ in ARMS])
    _, _, right_vectors = np.linalg.svd(shift_matrix, full_matrices=False)   # PCA of the shifts (about the origin)
    view = right_vectors[:2].T
    if (shift_matrix[0] @ view)[0] < 0:   # zebrafish arrow points right
        view[:, 0] *= -1
    if (shift_matrix[0] @ view)[1] < 0:
        view[:, 1] *= -1

    uninjured_points, shown = [], []
    for arm_name, _, _, color in ARMS:
        injured_points = []
        for index in members[arm_name][cell_type]:
            group = groups[index]
            uninjured_rows = np.concatenate(group["uninjured_rows"])
            injured_rows = np.concatenate(group["injured_rows"])
            center = np.mean([latent[rows].mean(axis=0) for rows in group["uninjured_rows"]], axis=0)
            spread = np.maximum(latent[uninjured_rows].std(axis=0), 1e-3)
            uninjured_points.append(((latent[uninjured_rows] - center) / spread) @ view)
            injured_points.append(((latent[injured_rows] - center) / spread) @ view)
        points = np.concatenate(injured_points)
        points = points[random.choice(len(points), min(CELLS_SHOWN, len(points)), replace=False)]
        axis.scatter(*points.T, s=4, color=color, alpha=0.3, linewidths=0, rasterized=True, zorder=2)
        shown.append(points)
    uninjured_points = np.concatenate(uninjured_points)
    uninjured_points = uninjured_points[random.choice(len(uninjured_points),
                                                      min(CELLS_SHOWN, len(uninjured_points)), replace=False)]
    axis.scatter(*uninjured_points.T, s=4, color="#999999", alpha=0.25, linewidths=0, rasterized=True, zorder=1)
    shown.append(uninjured_points)
    for arm_name, _, _, color in ARMS:
        axis.annotate("", xy=directions[arm_name] @ view, xytext=(0, 0), zorder=4,
                      arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.5, mutation_scale=16))
    shown = np.concatenate(shown + [shift_matrix @ view])
    low, high = np.percentile(shown, 2, axis=0), np.percentile(shown, 98, axis=0)
    axis.set_xlim(min(low[0], 0) - 0.5, high[0] + 0.5)
    axis.set_ylim(min(low[1], 0) - 0.5, high[1] + 0.5)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("shift PC 1", fontsize=8)
    axis.set_ylabel("shift PC 2", fontsize=8)
    row = table[table["cell_type"] == cell_type].iloc[0]
    low_count = bool(row["low_count"])
    axis.set_title(shared.nice(cell_type) + ("  (low count)" if low_count else "") + "\n" + counts_text(row),
                   fontsize=8, loc="left", color="#888888" if low_count else "black")
    if low_count:
        for spine in axis.spines.values():
            spine.set_linestyle("--")
            spine.set_edgecolor("#999999")
    regenerating = shared.cosine(directions["zebrafish"], directions["mouse regenerating"])
    scarring = shared.cosine(directions["zebrafish"], directions["mouse scarring"])
    mouse_pair = shared.cosine(directions["mouse regenerating"], directions["mouse scarring"])
    axis.text(0.0, -0.1, f"cos(zf, mouse regen) = {regenerating:.2f}\ncos(zf, mouse scar) = {scarring:.2f}\n"
              f"cos(mouse regen, mouse scar) = {mouse_pair:.2f}", transform=axis.transAxes, fontsize=7,
              va="top", ha="left")


def counts_text(row, separator="  "):
    """'n injured/uninjured: zf a/b  regen c/d  scar e/f' for one cell type."""
    parts = [f"{short} {row[arm + ' injured']}/{row[arm + ' uninjured']}" for arm, short in
             [("zebrafish", "zf"), ("mouse regenerating", "regen"), ("mouse scarring", "scar")]]
    return separator.join(parts)


def arrows_figure(latent, groups, members, directions, tissue, table):
    cell_types = sorted(directions)
    columns = min(PANELS_PER_ROW, len(cell_types))
    rows = int(np.ceil(len(cell_types) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.3 * columns, 3.4 * rows), squeeze=False,
                                gridspec_kw=dict(wspace=0.4, hspace=0.65))
    for axis, cell_type in zip(axes.ravel(), cell_types):
        draw_arrows_panel(axis, latent, groups, members, directions, cell_type, table)
    for axis in axes.ravel()[len(cell_types):]:
        axis.set_visible(False)
    names = TISSUES[tissue]
    labels = {"zebrafish": names["zebrafish_name"] + " (regenerating)",
              "mouse regenerating": names["regenerating_name"] + " (regenerating)",
              "mouse scarring": names["scarring_name"] + " (scarring)"}
    handles = [plt.Line2D([], [], color=color, linewidth=2.5, label=labels[arm_name]) for arm_name, _, _, color in ARMS]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", color="#999999", label="uninjured cells (all arms)"))
    note = ("\nPanel titles: n injured/uninjured cells per arm. Dashed grey panels: low count "
            f"(< {LOW_COUNT} cells in a condition).")
    if names["shared_controls"]:
        note += "\nNote: the two mouse arms share uninjured controls."
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, bottom_of_drawing(figure)), ncol=2, frameon=False, fontsize=8.5,
                  title=f"Arrows: uninjured mean to injured mean in {shared.MODEL_LABEL} z (scaled by uninjured SD).{note}",
                  title_fontsize=8)
    figure.suptitle(f"{tissue}: injury shifts in the {shared.MODEL_LABEL} shared space", fontsize=11, x=0.08, ha="left", y=0.99)
    figure.savefig(OUTPUT_FOLDER / f"{tissue}_latent_arrows.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def draw_bars(axis, table):
    cell_types = sorted(table["cell_type"].unique())
    width = 0.27
    for offset, (comparison, _, _, color) in zip([-width, 0, width], COMPARISONS):
        part = table[table["comparison"] == comparison].set_index("cell_type").loc[cell_types]
        for position, (cell_type, row) in enumerate(part.iterrows()):
            low_count = bool(row["low_count"])
            axis.bar(position + offset, row["cosine"], width, color=color, alpha=0.4 if low_count else 1.0,
                     hatch="////" if low_count else None, edgecolor="white" if low_count else color, linewidth=0,
                     yerr=[[row["cosine"] - row["ci_low"]], [row["ci_high"] - row["cosine"]]],
                     error_kw=dict(linewidth=0.9, capsize=2, ecolor="#333333"))
    axis.axhline(0, color="black", linewidth=0.6)
    first_rows = table.drop_duplicates("cell_type").set_index("cell_type").loc[cell_types]
    labels = [shared.nice(cell_type).replace(" ", "\n", 1) if len(cell_type) > 12 else shared.nice(cell_type)
              for cell_type in cell_types]
    labels = [label + ("*" if row["low_count"] else "") + "\n" + counts_text(row, separator="\n")
              for label, (_, row) in zip(labels, first_rows.iterrows())]
    axis.set_xticks(range(len(cell_types)), labels, fontsize=7)
    for tick, (_, row) in zip(axis.get_xticklabels(), first_rows.iterrows()):
        if row["low_count"]:
            tick.set_color("#888888")
    axis.set_ylim(-1, 1)
    axis.grid(axis="y", color="#eeeeee", linewidth=0.8)
    axis.set_axisbelow(True)


def bars_legend(figure, shared_controls_note):
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=comparison) for comparison, _, _, color in COMPARISONS]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#888888", alpha=0.4, hatch="////", edgecolor="white",
                                 label=f"* low count (< {LOW_COUNT} cells in a condition)"))
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, bottom_of_drawing(figure)), ncol=2, frameon=False,
                  fontsize=8.5, title=("error bars: 95% bootstrap CI over cells; under each cell type: "
                                       "n injured/uninjured cells per arm"
                                       + (f"\nNote: {shared_controls_note}" if shared_controls_note else "")),
                  title_fontsize=8)


def bars_figure(table, tissue):
    cell_types = table["cell_type"].nunique()
    figure, axis = plt.subplots(figsize=(max(6, 1.25 * cell_types + 1.5), 4))
    draw_bars(axis, table)
    axis.set_ylabel(f"cosine of injury shifts ({shared.MODEL_LABEL} z)")
    names = TISSUES[tissue]
    axis.set_title(f"{tissue}: {names['zebrafish_name']} vs {names['regenerating_name']} / {names['scarring_name']}",
                   fontsize=10, loc="left")
    bars_legend(figure, "the two mouse arms share uninjured controls" if names["shared_controls"] else "")
    figure.savefig(OUTPUT_FOLDER / f"{tissue}_cosine_bars.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
    table.to_csv(OUTPUT_FOLDER / f"{tissue}_cosines.csv", index=False)


def overview_figure(tables):
    widths = [table["cell_type"].nunique() for table in tables.values()]
    figure, axes = plt.subplots(1, len(tables), figsize=(1.15 * sum(widths) + 2, 4.4), sharey=True,
                                gridspec_kw=dict(width_ratios=widths, wspace=0.08))
    for axis, (tissue, table) in zip(axes, tables.items()):
        draw_bars(axis, table)
        axis.set_title(tissue, fontsize=10, fontweight="bold", loc="left")
    axes[0].set_ylabel(f"cosine of injury shifts ({shared.MODEL_LABEL} z)")
    bars_legend(figure, SHARED_CONTROLS_NOTE)
    figure.savefig(OUTPUT_FOLDER / "all_tissues_cosine_bars.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def make_all(latent, cell_info, groups):
    """Every by-tissue figure and table for one latent space; returns the cosine table of all tissues."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    tables, inclusions = {}, []
    for tissue in TISSUES:
        table, directions, members = tissue_cosines(latent, groups, tissue)
        print(tissue, "cell types in all conditions:", sorted(directions))
        inclusion = cell_type_inclusion(cell_info, members, tissue)
        inclusion.to_csv(OUTPUT_FOLDER / f"{tissue}_cell_types.csv", index=False)
        inclusions.append(inclusion)
        arrows_figure(latent, groups, members, directions, tissue, table)
        bars_figure(table, tissue)
        tables[tissue] = table
    overview_figure(tables)
    everything = pd.concat(tables.values(), ignore_index=True)
    everything["note"] = SHARED_CONTROLS_NOTE
    everything.to_csv(OUTPUT_FOLDER / "all_tissues_cosines.csv", index=False)
    pd.concat(inclusions, ignore_index=True).to_csv(OUTPUT_FOLDER / "all_tissues_cell_types.csv", index=False)
    return everything, inclusions


if __name__ == "__main__":
    latents, cell_info, _ = shared.load_cache()
    groups = shared.comparison_groups(cell_info)
    everything, inclusions = make_all(latents["Discover"], cell_info, groups)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(everything[["tissue", "cell_type", "comparison", "cosine", "ci_low", "ci_high", "low_count"]].round(3).to_string())
    for inclusion in inclusions:
        print(inclusion[["tissue", "cell_type", "included", "reason dropped"]].to_string())
