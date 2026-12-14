"""Do zebrafish regeneration and mouse regeneration share cell-type injury responses that differ from mouse scarring?

Four poster figures that test this claim (a negative result is reported as it is). Public studies only (the Huang lab
tendon data is not used). Every cell of the six public studies is used (128,824 cells).

    A  activation per cell type: zebrafish regenerating (x) vs mouse regenerating and vs mouse scarring (y),
       one panel per model (PCA, scGen, Discover), Spearman r with a 95% bootstrap CI over cell types.
       Source: outputs/draft_full/injury_response/<model>/activation.csv (the full run).
    B  cosine similarity of injury-shift directions in the Discover shared space z, zebrafish vs each mouse study arm
       (P1 heart, digit tip distal, skin wound centre | P8 heart, digit tip proximal, skin wound edge), per cell type,
       with a 95% bootstrap CI over cells. Only Discover: scGen and PCA have a separate latent space per species,
       so a zebrafish and a mouse direction cannot be compared there.
    C  arm x arm cosine (averaged over shared cell types), hierarchically clustered.
    D  overlap of the top 100 injury-up genes (1:1 orthologs only), zebrafish vs mouse regenerating and vs mouse
       scarring, per cell type, Jaccard index with a gene-label permutation null (1000 shuffles).

The latents for B and C come from the models saved in data/models/public_six_studies/ (fitted on up to 1000 cells
per sample); here they embed every cell (no refitting). The first run saves the latents and the pseudobulk means to
data/cache/ so later runs only redraw.

Run from anywhere: python src/milestone3/tests/make_shared_regeneration_figures.py
Writes PNG (dpi 200) + CSV per figure to outputs/draft_full/shared_regeneration/.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse, stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

TESTS_FOLDER = Path(__file__).resolve().parent
sys.path.append(str(TESTS_FOLDER.parent / "modules"))
sys.path.append(str(TESTS_FOLDER.parent / "modules" / "draft"))
import preprocess_data

OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "draft_full" / "shared_regeneration"
ACTIVATION_FOLDER = preprocess_data.RESULTS_FOLDER / "draft_full" / "injury_response"
CACHE_FOLDER = preprocess_data.REPOSITORY / "data" / "cache" / "shared_regeneration"
GENE_TABLE = preprocess_data.REPOSITORY / "data" / "matched" / "gene_table.csv"
ACCESSIONS = ["GSE145980", "GSE137971", "GSE306419", "GSE153480", "GSE135985", "GSE155678"]
MODELS = ["PCA", "scGen", "Discover"]
MODEL_LABEL = "Discover"     # name of the Discover run in figure titles (B, C and the by-tissue figures)
MIN_CELLS = 20                 # a cell type needs this many injured and uninjured cells in a group (as in scGen.py)
BOOTSTRAP_CELL_TYPES = 2000    # bootstrap draws over cell types (figure A)
BOOTSTRAP_CELLS = 300          # bootstrap draws over cells (figure B)
PERMUTATIONS = 1000            # gene-label shuffles (figure D)
TOP_GENES = 100
MIN_DETECTED = 0.05            # a gene counts for a cell type if at least 5% of its cells detect it in both species
SEED = 0

ZEBRAFISH_COLOR = "#2a9d55"
REGENERATING_COLOR = "#2f6fbf"
SCARRING_COLOR = "#c8632b"
# study-level arms: (name, study, outcome, color)
ZEBRAFISH_ARMS = [("zebrafish fin", "GSE137971", "regenerating", "#1b7a3e"),
                  ("zebrafish heart", "GSE145980", "regenerating", "#2a9d55"),
                  ("zebrafish skin", "GSE306419", "regenerating", "#7cc98f")]
MOUSE_REGENERATING_ARMS = [("neonatal P1 heart", "GSE153480", "regenerating", "#6a3d9a"),
                           ("digit tip distal", "GSE135985", "regenerating", "#2f6fbf"),
                           ("skin wound centre", "GSE155678", "regenerating", "#8fbbe8")]
MOUSE_SCARRING_ARMS = [("P8 heart", "GSE153480", "scarring", "#8c2d04"),
                       ("digit tip proximal", "GSE135985", "scarring", "#c8632b"),
                       ("skin wound edge", "GSE155678", "scarring", "#f2a65a")]
MOUSE_ARMS = MOUSE_REGENERATING_ARMS + MOUSE_SCARRING_ARMS
ALL_ARMS = ZEBRAFISH_ARMS + MOUSE_ARMS
# the same study gives one regenerating and one scarring arm: compare these in pairs
PAIRS = [("heart (P1 vs P8)", "neonatal P1 heart", "P8 heart"),
         ("digit tip (distal vs proximal)", "digit tip distal", "digit tip proximal"),
         ("skin (wound centre vs edge)", "skin wound centre", "skin wound edge")]

random = np.random.default_rng(SEED)


def nice(cell_type):
    return cell_type.replace("_", " ")


def save(figure, table, name):
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_FOLDER / f"{name}.png", dpi=200, bbox_inches="tight")
    table.to_csv(OUTPUT_FOLDER / f"{name}.csv", index=False)
    plt.close(figure)
    print("wrote", OUTPUT_FOLDER / f"{name}.png", "and .csv")


def cosine(first, second):
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


def interval(values):
    """95% percentile interval of bootstrap or null values."""
    return np.nanpercentile(values, 2.5), np.nanpercentile(values, 97.5)


# =====================================================================================================
# Figure A: activation per cell type (from the full run's activation tables)
# =====================================================================================================
def arm_of(row):
    return f"{row['species']} {row['outcome']}"


def activation_per_cell_type(model_name):
    table = pd.read_csv(ACTIVATION_FOLDER / model_name / "activation.csv")
    table["arm"] = table.apply(arm_of, axis=1)
    wide = table.groupby(["cell_type", "arm"])["activation"].mean().unstack()
    return wide.dropna(subset=["zebrafish regenerating", "mouse regenerating", "mouse scarring"])


def spearman_with_interval(x_values, y_values, other_y_values):
    """Spearman r of (x, y) and of (x, other y), and of their difference, with a bootstrap over cell types."""
    x_values, y_values, other_y_values = map(np.asarray, (x_values, y_values, other_y_values))
    first = stats.spearmanr(x_values, y_values)[0]
    second = stats.spearmanr(x_values, other_y_values)[0]
    draws = []
    for _ in range(BOOTSTRAP_CELL_TYPES):
        rows = random.choice(len(x_values), len(x_values), replace=True)
        if len(np.unique(rows)) < 3:
            continue
        with np.errstate(invalid="ignore"):
            draw_first = stats.spearmanr(x_values[rows], y_values[rows])[0]
            draw_second = stats.spearmanr(x_values[rows], other_y_values[rows])[0]
        draws.append((draw_first, draw_second, draw_first - draw_second))
    draws = np.array(draws)
    return first, second, interval(draws[:, 0]), interval(draws[:, 1]), interval(draws[:, 2])


def figure_a():
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw=dict(wspace=0.28))
    rows = []
    for axis, model_name in zip(axes, MODELS):
        wide = activation_per_cell_type(model_name)
        x = wide["zebrafish regenerating"]
        r_regenerating, r_scarring, ci_regenerating, ci_scarring, ci_difference = spearman_with_interval(
            x, wide["mouse regenerating"], wide["mouse scarring"])
        axis.scatter(x, wide["mouse regenerating"], color=REGENERATING_COLOR, s=40, zorder=3)
        axis.scatter(x, wide["mouse scarring"], color=SCARRING_COLOR, s=40, marker="s", zorder=3)
        for cell_type in wide.index:
            # a thin line joins the two mouse values of one cell type
            axis.plot([x[cell_type]] * 2, [wide.loc[cell_type, "mouse regenerating"], wide.loc[cell_type, "mouse scarring"]],
                      color="#bbbbbb", linewidth=0.8, zorder=1)
            axis.annotate(nice(cell_type), (x[cell_type], max(wide.loc[cell_type, ["mouse regenerating", "mouse scarring"]])),
                          xytext=(3, 3), textcoords="offset points", fontsize=7, color="#444444")
        axis.set_xlabel("zebrafish regenerating activation A")
        axis.set_ylabel("mouse activation A")
        axis.set_title(f"{model_name} (n = {len(wide)} cell types)\n"
                       f"r regenerating = {r_regenerating:.2f} [{ci_regenerating[0]:.2f}, {ci_regenerating[1]:.2f}]\n"
                       f"r scarring = {r_scarring:.2f} [{ci_scarring[0]:.2f}, {ci_scarring[1]:.2f}]\n"
                       f"difference = {r_regenerating - r_scarring:.2f} [{ci_difference[0]:.2f}, {ci_difference[1]:.2f}]",
                       fontsize=9, loc="left")
        for cell_type in wide.index:
            rows.append(dict(model=model_name, cell_type=cell_type,
                             zebrafish_regenerating=x[cell_type],
                             mouse_regenerating=wide.loc[cell_type, "mouse regenerating"],
                             mouse_scarring=wide.loc[cell_type, "mouse scarring"],
                             spearman_regenerating=r_regenerating, ci_low_regenerating=ci_regenerating[0],
                             ci_high_regenerating=ci_regenerating[1],
                             spearman_scarring=r_scarring, ci_low_scarring=ci_scarring[0], ci_high_scarring=ci_scarring[1],
                             spearman_difference=r_regenerating - r_scarring,
                             ci_low_difference=ci_difference[0], ci_high_difference=ci_difference[1]))
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=REGENERATING_COLOR, label="mouse regenerating"),
               plt.Line2D([], [], marker="s", linestyle="", color=SCARRING_COLOR, label="mouse scarring")]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=10)
    figure.suptitle("A. Activation per cell type: does zebrafish activation track mouse regenerating more than mouse "
                    "scarring?  (Spearman r, 95% bootstrap CI over cell types)", fontsize=11, y=1.10)
    save(figure, pd.DataFrame(rows), "A_activation_scatter")


# =====================================================================================================
# Cells, latents and pseudobulk means (computed once, then read from data/cache/)
# =====================================================================================================
def load_all_cells():
    import anndata as ad
    import match_genes
    import label_cell_types
    studies = []
    for accession in ACCESSIONS:
        adata = match_genes.load(accession)
        labels = label_cell_types.load(accession)
        adata.obs["cell_type"] = labels.loc[adata.obs_names, "cell_type"].values
        studies.append(adata)
        print(f"{accession}: {adata.n_obs} cells")
    combined = ad.concat(studies, join="inner", merge="first")
    combined.obs_names_make_unique()
    print("all cells:", combined.shape)
    return combined


def build_cache():
    import tendon        # only for load_models (the six-study models); no tendon data is read
    import injury_response
    CACHE_FOLDER.mkdir(parents=True, exist_ok=True)
    cells = load_all_cells()
    models = tendon.load_models()
    latents = injury_response.embed(models, cells)
    np.savez_compressed(CACHE_FOLDER / "latents.npz", **latents)
    columns = ["species", "study", "sample", "group", "outcome", "phase", "injured", "cell_type"]
    cells.obs[columns].to_csv(CACHE_FOLDER / "cell_info.csv")

    # pseudobulk: per study, sample and cell type, the mean CP10k and the detected fraction of every gene
    counts = sparse.csr_matrix(cells.layers["counts"], dtype=np.float64)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    normalised = sparse.diags(1e4 / np.maximum(totals, 1)) @ counts
    detected = (counts > 0).astype(np.float64)
    keys = cells.obs["sample"].astype(str) + "|" + cells.obs["cell_type"].astype(str)
    codes, names = pd.factorize(keys)
    indicator = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(names), len(codes)))
    sizes = np.asarray(indicator.sum(axis=1)).ravel()
    means = (indicator @ normalised).toarray() / sizes[:, None]
    fractions = (indicator @ detected).toarray() / sizes[:, None]
    np.savez_compressed(CACHE_FOLDER / "pseudobulk.npz", means=means, fractions=fractions, sizes=sizes,
                        names=np.array(names, dtype=str), genes=np.array(cells.var_names, dtype=str))


def load_cache():
    if not (CACHE_FOLDER / "pseudobulk.npz").exists():
        build_cache()
    latents = dict(np.load(CACHE_FOLDER / "latents.npz"))
    cell_info = pd.read_csv(CACHE_FOLDER / "cell_info.csv", index_col=0)
    cell_info["injured"] = cell_info["injured"].astype(str).str.lower() == "true"
    pseudobulk = dict(np.load(CACHE_FOLDER / "pseudobulk.npz"))
    return latents, cell_info, pseudobulk


def is_real_cell_type(cell_type):
    return isinstance(cell_type, str) and "unassigned" not in cell_type and "_only_" not in cell_type


def comparison_groups(cell_info):
    """One entry per study, outcome, phase and cell type with enough cells: which samples are injured/uninjured
    and the row numbers of their cells (uninjured cells come from the same group, e.g. P1 hearts for P1 injured)."""
    groups = []
    injured_all = cell_info["injured"].to_numpy()
    for (study, outcome, phase, cell_type), cells in cell_info[injured_all].groupby(
            ["study", "outcome", "phase", "cell_type"]):
        if not is_real_cell_type(cell_type):
            continue
        injured = cell_info.index.isin(cells.index)
        uninjured = ((cell_info["study"] == study) & (cell_info["cell_type"] == cell_type)
                     & cell_info["group"].isin(cells["group"].unique())).to_numpy() & ~injured_all
        if injured.sum() < MIN_CELLS or uninjured.sum() < MIN_CELLS:
            continue
        rows_by_sample = lambda mask: [np.flatnonzero(mask & (cell_info["sample"] == sample).to_numpy())
                                       for sample in cell_info["sample"][mask].unique()]
        groups.append(dict(study=study, outcome=outcome, phase=phase, cell_type=cell_type,
                           species=cells["species"].iloc[0],
                           injured_samples=list(cell_info["sample"][injured].unique()),
                           uninjured_samples=list(cell_info["sample"][uninjured].unique()),
                           injured_rows=rows_by_sample(injured), uninjured_rows=rows_by_sample(uninjured)))
    return groups


# =====================================================================================================
# Figures B and C: injury-shift directions in Discover z
# =====================================================================================================
def scaled_shift(latent, group, resample=False):
    """Injury shift (samples weighted equally) divided by the cell-to-cell SD of the uninjured cells.
    With resample=True the cells inside every sample are drawn again with replacement (bootstrap over cells)."""
    def draw(rows):
        return random.choice(rows, len(rows), replace=True) if resample else rows
    injured = [draw(rows) for rows in group["injured_rows"]]
    uninjured = [draw(rows) for rows in group["uninjured_rows"]]
    shift = (np.mean([latent[rows].mean(axis=0) for rows in injured], axis=0)
             - np.mean([latent[rows].mean(axis=0) for rows in uninjured], axis=0))
    spread = np.maximum(latent[np.concatenate(uninjured)].std(axis=0), 1e-3)
    return shift / spread


def arm_direction(directions, groups, studies, outcome, cell_type):
    """Average scaled shift over the phases (and studies) of one arm; None if the arm has no such cell type."""
    chosen = [direction for direction, group in zip(directions, groups)
              if group["study"] in studies and group["outcome"] == outcome and group["cell_type"] == cell_type]
    return np.mean(chosen, axis=0) if chosen else None


def direction_cosines(latent, groups):
    """Cosine of zebrafish (all three studies) vs every mouse study arm, per cell type, with bootstrap draws."""
    observed = [scaled_shift(latent, group) for group in groups]
    draws = [[scaled_shift(latent, group, resample=True) for group in groups] for _ in range(BOOTSTRAP_CELLS)]
    zebrafish_studies = [study for _, study, _, _ in ZEBRAFISH_ARMS]
    cell_types = sorted({group["cell_type"] for group in groups})
    rows, draw_table = [], {}
    for cell_type in cell_types:
        zebrafish = arm_direction(observed, groups, zebrafish_studies, "regenerating", cell_type)
        if zebrafish is None:
            continue
        for arm_name, study, outcome, _ in MOUSE_ARMS:
            mouse = arm_direction(observed, groups, [study], outcome, cell_type)
            if mouse is None:
                continue
            values = np.array([cosine(arm_direction(draw, groups, zebrafish_studies, "regenerating", cell_type),
                                      arm_direction(draw, groups, [study], outcome, cell_type)) for draw in draws])
            draw_table[(cell_type, arm_name)] = values
            low, high = interval(values)
            rows.append(dict(cell_type=cell_type, mouse_arm=arm_name, mouse_outcome=outcome, study=study,
                             cosine=cosine(zebrafish, mouse), ci_low=low, ci_high=high))
    return pd.DataFrame(rows), draw_table


def figure_b(table, draw_table):
    cell_types = sorted(table["cell_type"].unique())
    figure, (axis, summary_axis) = plt.subplots(1, 2, figsize=(14, 0.55 * len(cell_types) + 2.5),
                                                gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.45))
    offsets = np.linspace(-0.3, 0.3, len(MOUSE_ARMS))
    for offset, (arm_name, _, outcome, color) in zip(offsets, MOUSE_ARMS):
        part = table[table["mouse_arm"] == arm_name]
        y = np.array([cell_types.index(cell_type) for cell_type in part["cell_type"]]) + offset
        axis.errorbar(part["cosine"], y, xerr=[part["cosine"] - part["ci_low"], part["ci_high"] - part["cosine"]],
                      fmt="o" if outcome == "regenerating" else "s", color=color, markersize=5, capsize=0,
                      linewidth=1.2, label=f"{arm_name} ({outcome})")
    for position in np.arange(len(cell_types) - 1) + 0.5:
        axis.axhline(position, color="#eeeeee", linewidth=0.8)
    axis.axvline(0, color="black", linewidth=0.6)
    axis.set_yticks(range(len(cell_types)), [nice(cell_type) for cell_type in cell_types])
    axis.invert_yaxis()
    axis.set_xlim(-1, 1)
    axis.set_xlabel(f"cosine (zebrafish injury shift, mouse injury shift) in {MODEL_LABEL} z")
    axis.set_title("per cell type (95% bootstrap CI over cells)", fontsize=10, loc="left")
    axis.legend(loc="upper left", bbox_to_anchor=(0.0, -0.08), ncol=2, frameon=False, fontsize=8.5)

    # paired within each study: regenerating arm minus scarring arm, over the cell types both arms have
    summary_rows = []
    for pair_name, regenerating_arm, scarring_arm in PAIRS:
        both = sorted(set(table.loc[table["mouse_arm"] == regenerating_arm, "cell_type"])
                      & set(table.loc[table["mouse_arm"] == scarring_arm, "cell_type"]))
        if not both:
            continue
        observed = np.mean([table.set_index(["cell_type", "mouse_arm"]).loc[(cell_type, regenerating_arm), "cosine"]
                            - table.set_index(["cell_type", "mouse_arm"]).loc[(cell_type, scarring_arm), "cosine"]
                            for cell_type in both])
        values = np.mean([draw_table[(cell_type, regenerating_arm)] - draw_table[(cell_type, scarring_arm)]
                          for cell_type in both], axis=0)
        low, high = interval(values)
        summary_rows.append(dict(cell_type="mean over " + ", ".join(both), mouse_arm=pair_name,
                                 mouse_outcome="regenerating minus scarring", study="", cosine=observed,
                                 ci_low=low, ci_high=high, n_cell_types=len(both)))
    summary = pd.DataFrame(summary_rows)
    y = np.arange(len(summary))
    summary_axis.errorbar(summary["cosine"], y, xerr=[summary["cosine"] - summary["ci_low"],
                                                       summary["ci_high"] - summary["cosine"]],
                          fmt="D", color="#333333", markersize=6, capsize=3)
    summary_axis.axvline(0, color="black", linewidth=0.6)
    summary_axis.set_yticks(y, [f"{name}\n(n = {count} cell types)" for name, count in
                                zip(summary["mouse_arm"], summary["n_cell_types"])])
    summary_axis.invert_yaxis()
    summary_axis.set_ylim(len(summary) - 0.5, -0.5)
    summary_axis.set_xlabel("mean cosine difference\n(regenerating arm minus scarring arm of the same study)")
    summary_axis.set_title("> 0: zebrafish closer to the regenerating arm", fontsize=10, loc="left")
    figure.suptitle(f"B. {MODEL_LABEL} z: does the zebrafish injury shift point the same way as mouse regenerating\n"
                    "or mouse scarring shifts?  (zebrafish = fin, heart and skin pooled)", fontsize=11, x=0.08,
                    ha="left", y=0.97)
    save(figure, pd.concat([table, summary], ignore_index=True), "B_direction_cosine")


def figure_c(latent, groups):
    """Arm x arm cosine averaged over the cell types both arms have, clustered by average linkage on 1 - cosine."""
    directions = [scaled_shift(latent, group) for group in groups]
    names = [name for name, _, _, _ in ALL_ARMS]
    size = len(ALL_ARMS)
    matrix, shared_counts = np.full((size, size), np.nan), np.zeros((size, size), dtype=int)
    cell_types = sorted({group["cell_type"] for group in groups})
    for first_index, (_, first_study, first_outcome, _) in enumerate(ALL_ARMS):
        for second_index, (_, second_study, second_outcome, _) in enumerate(ALL_ARMS):
            values = []
            for cell_type in cell_types:
                first = arm_direction(directions, groups, [first_study], first_outcome, cell_type)
                second = arm_direction(directions, groups, [second_study], second_outcome, cell_type)
                if first is not None and second is not None:
                    values.append(cosine(first, second))
            if values:
                matrix[first_index, second_index] = np.mean(values)
                shared_counts[first_index, second_index] = len(values)
    distance = 1 - np.nan_to_num(matrix, nan=0.0)
    np.fill_diagonal(distance, 0)
    distance = (distance + distance.T) / 2
    linkage = hierarchy.linkage(squareform(distance, checks=False), method="average")

    figure = plt.figure(figsize=(9, 9.5))
    dendrogram_axis = figure.add_axes([0.25, 0.80, 0.60, 0.12])
    heatmap_axis = figure.add_axes([0.25, 0.18, 0.60, 0.60])
    colorbar_axis = figure.add_axes([0.88, 0.18, 0.025, 0.60])
    order = hierarchy.dendrogram(linkage, ax=dendrogram_axis, color_threshold=0, above_threshold_color="#555555",
                                 no_labels=True)["leaves"]
    dendrogram_axis.axis("off")
    shown = matrix[np.ix_(order, order)]
    image = heatmap_axis.imshow(shown, cmap="RdBu_r", vmin=-1, vmax=1)
    for row in range(size):
        for column in range(size):
            if not np.isnan(shown[row, column]) and row != column:
                heatmap_axis.text(column, row, f"{shown[row, column]:.2f}\n({shared_counts[order[row], order[column]]})",
                                  ha="center", va="center", fontsize=6.5,
                                  color="white" if abs(shown[row, column]) > 0.6 else "black")
    labels = [names[index] for index in order]
    heatmap_axis.set_xticks(range(size), labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
    heatmap_axis.set_yticks(range(size), labels, fontsize=9)
    for tick_labels in [heatmap_axis.get_xticklabels(), heatmap_axis.get_yticklabels()]:
        for label in tick_labels:
            label.set_color(dict((name, color) for name, _, _, color in ALL_ARMS)[label.get_text()])
            label.set_fontweight("bold")
    figure.colorbar(image, cax=colorbar_axis, label="mean cosine of injury shifts over shared cell types")
    figure.suptitle(f"C. {MODEL_LABEL} z: arm x arm similarity of injury shifts (number of shared cell types in brackets),\n"
                    "average-linkage clustering on 1 - cosine. Green = zebrafish, blue/purple = mouse regenerating, "
                    "orange/brown = mouse scarring", fontsize=9.5, x=0.08, ha="left", y=0.99)
    rows = [dict(arm=names[first], other_arm=names[second], mean_cosine=matrix[first, second],
                 n_shared_cell_types=shared_counts[first, second], cluster_order=order.index(first))
            for first in range(size) for second in range(size)]
    save(figure, pd.DataFrame(rows), "C_arm_similarity_clustered")


# =====================================================================================================
# Figure D: top injury-up genes (1:1 orthologs), zebrafish vs mouse
# =====================================================================================================
def fold_changes(pseudobulk, groups, genes):
    """log2 fold change (injured vs uninjured, samples weighted equally, pseudocount 1 CP10k) per group."""
    index = {name: number for number, name in enumerate(pseudobulk["names"])}
    means = pseudobulk["means"][:, genes]
    results = []
    for group in groups:
        injured = np.mean([means[index[f"{sample}|{group['cell_type']}"]] for sample in group["injured_samples"]], axis=0)
        uninjured = np.mean([means[index[f"{sample}|{group['cell_type']}"]] for sample in group["uninjured_samples"]], axis=0)
        results.append(np.log2(injured + 1) - np.log2(uninjured + 1))
    return results


def detected_in_species(pseudobulk, cell_info, cell_type, species, genes):
    """Fraction of all cells of this cell type and species that detect each gene."""
    samples = cell_info.loc[cell_info["species"] == species, "sample"].unique()
    index = {name: number for number, name in enumerate(pseudobulk["names"])}
    rows = [index[f"{sample}|{cell_type}"] for sample in samples if f"{sample}|{cell_type}" in index]
    weights = pseudobulk["sizes"][rows]
    return (pseudobulk["fractions"][rows][:, genes] * weights[:, None]).sum(axis=0) / weights.sum()


def top_set(values, count=TOP_GENES):
    order = np.argsort(-values)[:count]
    return set(order[values[order] > 0])


def jaccard(first, second):
    return len(first & second) / len(first | second) if first | second else np.nan


def gene_overlaps(pseudobulk, cell_info, groups):
    one_to_one = set(pd.read_csv(GENE_TABLE).query("match_type == 'one_to_one'")["mouse_gene"].dropna())
    genes = np.flatnonzero([gene in one_to_one for gene in pseudobulk["genes"]])
    print("1:1 ortholog genes among the matched genes:", len(genes))
    changes = fold_changes(pseudobulk, groups, genes)
    zebrafish_studies = [study for _, study, _, _ in ZEBRAFISH_ARMS]
    arms = {"zebrafish regenerating": (zebrafish_studies, "regenerating"),
            "mouse regenerating": ([study for _, study, _, _ in MOUSE_REGENERATING_ARMS], "regenerating"),
            "mouse scarring": ([study for _, study, _, _ in MOUSE_SCARRING_ARMS], "scarring")}
    arms.update({name: ([study], outcome) for name, study, outcome, _ in MOUSE_ARMS})
    rows, null_rows = [], []
    for cell_type in sorted({group["cell_type"] for group in groups}):
        change_of_arm = {name: arm_direction(changes, groups, studies, outcome, cell_type)
                         for name, (studies, outcome) in arms.items()}
        if change_of_arm["zebrafish regenerating"] is None:
            continue
        # gene universe: 1:1 orthologs detected in >= 5% of this cell type in both species
        kept = ((detected_in_species(pseudobulk, cell_info, cell_type, "zebrafish", genes) >= MIN_DETECTED)
                & (detected_in_species(pseudobulk, cell_info, cell_type, "mouse", genes) >= MIN_DETECTED))
        zebrafish_values = change_of_arm["zebrafish regenerating"][kept]
        zebrafish_top = top_set(zebrafish_values)
        shuffled_tops = [top_set(random.permutation(zebrafish_values)) for _ in range(PERMUTATIONS)]
        for arm_name, values in change_of_arm.items():
            if arm_name == "zebrafish regenerating" or values is None:
                continue
            mouse_top = top_set(values[kept])
            observed = jaccard(zebrafish_top, mouse_top)
            null = np.array([jaccard(top, mouse_top) for top in shuffled_tops])
            rows.append(dict(cell_type=cell_type, mouse_arm=arm_name, n_genes_tested=int(kept.sum()),
                             n_zebrafish_top=len(zebrafish_top), n_mouse_top=len(mouse_top),
                             shared_genes=len(zebrafish_top & mouse_top), jaccard=observed,
                             null_mean=null.mean(), null_high=np.percentile(null, 95),
                             p_value=(1 + np.sum(null >= observed)) / (1 + PERMUTATIONS),
                             shared_gene_names=", ".join(sorted(pseudobulk["genes"][genes][kept][list(zebrafish_top & mouse_top)]))))
            null_rows.append(dict(cell_type=cell_type, mouse_arm=arm_name, null=null))
    return pd.DataFrame(rows), null_rows


def difference_test(table, null_rows, regenerating_arm, scarring_arm):
    """Jaccard(zebrafish, regenerating) - Jaccard(zebrafish, scarring), per cell type and averaged, against the
    same gene shuffles (one-sided: is the regenerating overlap larger?)."""
    nulls = {(row["cell_type"], row["mouse_arm"]): row["null"] for row in null_rows}
    indexed = table.set_index(["cell_type", "mouse_arm"])
    cell_types = sorted(set(table.loc[table["mouse_arm"] == regenerating_arm, "cell_type"])
                        & set(table.loc[table["mouse_arm"] == scarring_arm, "cell_type"]))
    rows, observed_all, null_all = [], [], []
    for cell_type in cell_types:
        observed = indexed.loc[(cell_type, regenerating_arm), "jaccard"] - indexed.loc[(cell_type, scarring_arm), "jaccard"]
        null = nulls[(cell_type, regenerating_arm)] - nulls[(cell_type, scarring_arm)]
        observed_all.append(observed)
        null_all.append(null)
        rows.append(dict(comparison=f"{regenerating_arm} minus {scarring_arm}", cell_type=cell_type,
                         jaccard_difference=observed, p_value=(1 + np.sum(null >= observed)) / (1 + PERMUTATIONS)))
    if cell_types:
        observed, null = np.mean(observed_all), np.mean(null_all, axis=0)
        rows.append(dict(comparison=f"{regenerating_arm} minus {scarring_arm}", cell_type="mean over cell types",
                         jaccard_difference=observed, p_value=(1 + np.sum(null >= observed)) / (1 + PERMUTATIONS)))
    return rows


def figure_d(table, null_rows):
    pooled = table[table["mouse_arm"].isin(["mouse regenerating", "mouse scarring"])]
    cell_types = sorted(pooled["cell_type"].unique())
    differences = pd.DataFrame(difference_test(table, null_rows, "mouse regenerating", "mouse scarring")
                               + sum([difference_test(table, null_rows, regenerating_arm, scarring_arm)
                                      for _, regenerating_arm, scarring_arm in PAIRS], []))

    figure, (axis, arm_axis) = plt.subplots(1, 2, figsize=(14, 0.5 * len(cell_types) + 2.8),
                                            gridspec_kw=dict(width_ratios=[1, 1.2], wspace=0.45))
    y = np.arange(len(cell_types))
    for offset, (arm_name, color, marker) in zip([-0.15, 0.15], [("mouse regenerating", REGENERATING_COLOR, "o"),
                                                                ("mouse scarring", SCARRING_COLOR, "s")]):
        part = pooled[pooled["mouse_arm"] == arm_name].set_index("cell_type").reindex(cell_types)
        axis.scatter(part["jaccard"], y + offset, color=color, marker=marker, s=35, zorder=3, label=f"zebrafish vs {arm_name}")
        axis.hlines(y + offset, 0, part["null_high"], color=color, alpha=0.25, linewidth=4, zorder=1)
        for row, (value, p_value) in enumerate(zip(part["jaccard"], part["p_value"])):
            if not np.isnan(value):
                axis.annotate(f"p={p_value:.3f}", (value, row + offset), xytext=(5, -3), textcoords="offset points",
                              fontsize=6.5, color=color)
    axis.set_yticks(y, [nice(cell_type) for cell_type in cell_types])
    axis.invert_yaxis()
    axis.set_xlabel(f"Jaccard index of the top {TOP_GENES} injury-up genes (1:1 orthologs)")
    axis.set_title("pooled mouse arms (shaded bar: 95th percentile of 1000 gene shuffles)", fontsize=9.5, loc="left")
    axis.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), ncol=1, frameon=False, fontsize=8.5)

    # per study arm, same layout as figure B
    offsets = np.linspace(-0.3, 0.3, len(MOUSE_ARMS))
    for offset, (arm_name, _, outcome, color) in zip(offsets, MOUSE_ARMS):
        part = table[table["mouse_arm"] == arm_name]
        rows = np.array([cell_types.index(cell_type) for cell_type in part["cell_type"] if cell_type in cell_types])
        part = part[part["cell_type"].isin(cell_types)]
        arm_axis.scatter(part["jaccard"], rows + offset, color=color, marker="o" if outcome == "regenerating" else "s",
                         s=28, zorder=3, label=f"{arm_name} ({outcome})")
        arm_axis.scatter(part["null_high"], rows + offset, color=color, marker="|", s=40, alpha=0.6, zorder=2)
    for position in np.arange(len(cell_types) - 1) + 0.5:
        arm_axis.axhline(position, color="#eeeeee", linewidth=0.8)
    arm_axis.set_yticks(y, [nice(cell_type) for cell_type in cell_types])
    arm_axis.invert_yaxis()
    arm_axis.set_xlabel(f"Jaccard index, zebrafish vs each mouse study arm (| = null 95th percentile)")
    arm_axis.set_title("mouse arms split by study", fontsize=9.5, loc="left")
    arm_axis.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), ncol=2, frameon=False, fontsize=8.5)
    text = "\n".join(f"{row.comparison.replace(' minus ', ' - ')}, {row.cell_type}: "
                     f"{row.jaccard_difference:+.3f} (p = {row.p_value:.3f})"
                     for row in differences[differences["cell_type"] == "mean over cell types"].itertuples())
    figure.text(0.08, -0.04, "Jaccard(zebrafish, regenerating) - Jaccard(zebrafish, scarring), "
                "one-sided permutation p:\n" + text, fontsize=8.5, va="top", ha="left", family="monospace")
    figure.suptitle("D. Shared injury-up genes: zebrafish (fin, heart, skin pooled) vs mouse regenerating and scarring",
                    fontsize=11, x=0.08, ha="left", y=0.96)
    save(figure, table, "D_gene_overlap")
    differences.to_csv(OUTPUT_FOLDER / "D_gene_overlap_differences.csv", index=False)
    return differences


# =====================================================================================================
if __name__ == "__main__":
    figure_a()
    latents, cell_info, pseudobulk = load_cache()
    print("cells:", len(cell_info))
    groups = comparison_groups(cell_info)
    cosines, draw_table = direction_cosines(latents["Discover"], groups)
    figure_b(cosines, draw_table)
    figure_c(latents["Discover"], groups)
    overlaps, null_rows = gene_overlaps(pseudobulk, cell_info, groups)
    differences = figure_d(overlaps, null_rows)
    pd.set_option("display.width", 250)
    print(cosines.round(3).to_string())
    print(overlaps.drop(columns="shared_gene_names").round(3).to_string())
    print(differences.round(3).to_string())
