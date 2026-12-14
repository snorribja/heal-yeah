"""Gene drivers: which genes drive each direction of a model's latent space.

Main method, the "decoder nudge": move every cell a little along a direction of the latent space, decode, and
average the change of each gene over the cells. For a latent dimension the cells are moved by one standard
deviation (SD) of that dimension, half a step down and half a step up:

    effect of gene g = average over cells of  decode(z + SD/2 * u)_g - decode(z - SD/2 * u)_g

so the effect is "change in log expression when this dimension moves by one SD". For PCA the decoder is linear and
this is exactly the loading times the SD, which is a check that the code is right. For a shift (the injury shift of
a cell type, or the species difference of a cell type) the start cells are moved by the whole shift:

    effect of gene g = average over the start cells of  decode(z + shift)_g - decode(z)_g

Check, the "correlation": the Pearson correlation, over the same cells, between each gene's observed expression and
the cells' position along the direction (z . u). It needs no decoder, but it also picks up genes that only happen to
go together with the direction. The agreement between the two rankings is reported per direction.

Gene categories: each decoder ranking goes into preranked GSEA (gseapy) with the MSigDB Hallmark sets
(data/reference/hallmark_mouse.json, the same file as the gene-program step).

Latent spaces. Each model is wrapped as a dict with its name, its latent values (cells x dimensions) and a decode
function decode(values, rows) that gives log-normalised expression for those cells:

    pca_space(model, adata)            PCA or probabilistic PCA (decoder is linear)
    scgen_space(model, adata)
    discover_spaces(model, adata)      two spaces: "DisCoVR z" (each cell keeps its own w) and "DisCoVR w" (keeps its z)
    scvi_space(model, adata)           integration.ScVI without labels (each cell keeps its own study)

DisCoVR and scVI decode gene proportions; they are put on the same scale as the others, log(1 + 10,000 x proportion).

Directions:

    dimension_directions(space, dimensions)      chosen latent dimensions (all when dimensions is None)
    top_dimensions(space, obs, factor)           the dimensions that carry the most variance of a factor
                                                 (species, cell type, ...), from factor_model.partition_per_dimension
    injury_directions(space, obs)                injury shift of every cell type, per species and outcome
    species_directions(space, obs)               mouse minus zebrafish, per shared cell type, uninjured cells only

Usage:
    spaces = [gene_drivers.pca_space(pca_model, adata), *gene_drivers.discover_spaces(discover_model, adata)]
    for space in spaces:
        directions = gene_drivers.injury_directions(space, adata.obs)
        drivers = gene_drivers.driver_table(space, adata, directions)     # one row per direction and gene
        sets = gene_drivers.gene_set_table(drivers)                       # GSEA per direction
"""
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy import sparse

import preprocess_data
import factor_model
import scGen

# ---------------- settings ----------------
MAX_CELLS = 5000              # cells used per direction (a random subset when there are more)
MIN_CELLS = 20                # a group needs this many cells on each side of a shift
BATCH_SIZE = 2048             # cells decoded at a time
SCALE = 10000                 # proportions are put on the log(1 + 10,000 x proportion) scale
TOP_GENES = 15                # genes listed (and drawn) per direction and sign
OVERLAP_GENES = 50            # top genes compared between the decoder and the correlation rankings
GSEA_PERMUTATIONS = 1000
MIN_GENES_PER_SET = 10        # a gene set needs this many of its genes among the model genes
HALLMARK_FILE = preprocess_data.REPOSITORY / "data" / "reference" / "hallmark_mouse.json"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "gene_drivers"


def dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def log_scale(proportions):
    return np.log1p(SCALE * proportions)


# ---------------- latent spaces ----------------
def pca_space(model, adata, name=None):
    """PCA or probabilistic PCA (pca.PCA / pca.ProbabilisticPCA)."""
    return dict(name=name or ("pPCA" if model.name == "probabilistic_pca" else "PCA"), genes=list(model.genes),
                latent=model.embed(adata), decode=lambda values, rows: model.decode(values))


def scgen_space(model, adata, name="scGen"):
    return dict(name=name, genes=list(model.genes), latent=model.embed(adata),
                decode=lambda values, rows: model.decode(values))


def discover_spaces(model, adata, names=("DisCoVR z", "DisCoVR w")):
    """Two spaces from one DisCoVR model: moving z with each cell's w kept, and moving w with each cell's z kept."""
    shared, specific = model.encode_all(adata)
    obs = adata.obs

    def decode_shared(values, rows):
        return log_scale(model.decode(values, specific[rows], obs.iloc[rows]))

    def decode_specific(values, rows):
        return log_scale(model.decode(shared[rows], values, obs.iloc[rows]))

    return [dict(name=names[0], genes=list(model.genes), latent=shared, decode=decode_shared),
            dict(name=names[1], genes=list(model.genes), latent=specific, decode=decode_specific)]


def scvi_space(model, adata, name="scVI"):
    """integration.ScVI (scVI, not scANVI). Each cell is decoded with its own study as the batch."""
    module = model.model.module
    batch_of_fitted_cells = np.asarray(model.model.adata_manager.get_from_registry("batch")).ravel()
    batch = batch_of_fitted_cells[model.adata.obs_names.get_indexer(adata.obs_names)]

    @torch.no_grad()
    def decode(values, rows):
        module.eval()
        latent = torch.tensor(values, dtype=torch.float32)
        batch_index = torch.tensor(batch[rows], dtype=torch.long).reshape(-1, 1)
        library = torch.zeros(len(rows), 1)                 # the proportions do not depend on the library size
        output = module.generative(z=latent, library=library, batch_index=batch_index)
        return log_scale(output["px"].scale.numpy())

    return dict(name=name, genes=list(model.adata.var_names), latent=model.embed(adata), decode=decode)


# ---------------- directions ----------------
def pick_cells(rows, seed=0):
    rows = np.asarray(rows)
    if len(rows) > MAX_CELLS:
        rows = np.sort(np.random.default_rng(seed).choice(rows, size=MAX_CELLS, replace=False))
    return rows


def dimension_directions(space, dimensions=None, label="", seed=0):
    """One direction per latent dimension: all cells (up to MAX_CELLS), moved by one SD of the dimension.
    label goes in front of the name, e.g. "species" gives "species dimension 3"."""
    latent = space["latent"]
    rows = pick_cells(np.arange(len(latent)), seed)
    dimensions = range(latent.shape[1]) if dimensions is None else dimensions
    directions = []
    for dimension in dimensions:
        move = np.zeros(latent.shape[1])
        move[dimension] = latent[:, dimension].std()
        directions.append(dict(name=f"{label} dimension {dimension}".strip(), kind="dimension", move=move,
                               start_rows=rows, rows=rows))
    return directions


def top_dimensions(space, obs, factor, number=3):
    """The dimensions holding the most variance from one factor (factor share x the dimension's share of variance)."""
    per_dimension = factor_model.partition_per_dimension(space["latent"], obs)
    if factor not in per_dimension.columns:
        return []
    variance_from_factor = per_dimension[factor] * per_dimension["share_of_total_variance"]
    return list(variance_from_factor.sort_values(ascending=False).index[:number])


def shift_direction(latent, obs, start, end, name, seed=0):
    """Average end sample minus average start sample (every sample counts once); the start cells are moved."""
    both = start | end
    cell_info = obs[both].assign(injured=end[both])         # scGen.injury_shift: "injured" side minus the other
    move = scGen.injury_shift(latent[both], cell_info)
    return dict(name=name, kind="shift", move=move, start_rows=pick_cells(np.where(start)[0], seed),
                rows=pick_cells(np.where(both)[0], seed))


def skip_cell_type(cell_type):
    return "unassigned" in cell_type or "_only_" in cell_type


def injury_directions(space, obs, seed=0):
    """Injury shift of every cell type, per species and outcome (all phases and studies of that outcome together).

    The uninjured cells come from the same uninjured group(s) as the injured cells, as in scGen.activation_table."""
    latent = space["latent"]
    injured_all = obs["injured"].astype(bool).to_numpy()
    group_column = "group" if "group" in obs.columns else "study"
    directions = []
    for (species, outcome, cell_type), cells in obs[injured_all].groupby(["species", "outcome", "cell_type"],
                                                                        observed=True):
        if skip_cell_type(cell_type):
            continue
        injured = obs.index.isin(cells.index)
        uninjured = ((obs["cell_type"] == cell_type) & obs[group_column].isin(cells[group_column].unique())
                     ).to_numpy() & ~injured_all
        if injured.sum() < MIN_CELLS or uninjured.sum() < MIN_CELLS:
            continue
        direction = shift_direction(latent, obs, uninjured, injured, f"injury {species} {outcome} {cell_type}", seed)
        direction.update(species=species, outcome=outcome, cell_type=cell_type)
        directions.append(direction)
    return directions


def species_directions(space, obs, seed=0):
    """Mouse minus zebrafish for every cell type found in both species, uninjured cells only.
    The zebrafish cells are moved, so a positive gene effect means higher in mouse."""
    latent = space["latent"]
    uninjured = ~obs["injured"].astype(bool).to_numpy()
    directions = []
    for cell_type in sorted(obs["cell_type"].astype(str).unique()):
        if skip_cell_type(cell_type):
            continue
        this_type = (obs["cell_type"].astype(str) == cell_type).to_numpy() & uninjured
        zebrafish = this_type & (obs["species"] == "zebrafish").to_numpy()
        mouse = this_type & (obs["species"] == "mouse").to_numpy()
        if zebrafish.sum() < MIN_CELLS or mouse.sum() < MIN_CELLS:
            continue
        direction = shift_direction(latent, obs, zebrafish, mouse, f"species {cell_type}", seed)
        direction.update(cell_type=cell_type)
        directions.append(direction)
    return directions


# ---------------- gene effects ----------------
def decoder_effect(space, direction):
    """Average decoded change of every gene (decoder nudge)."""
    rows = direction["start_rows"]
    start = space["latent"][rows]
    move = np.asarray(direction["move"], dtype=start.dtype)
    if direction["kind"] == "dimension":
        low, high = start - move / 2, start + move / 2
    else:
        low, high = start, start + move
    total = 0.0
    for first in range(0, len(rows), BATCH_SIZE):
        part = slice(first, first + BATCH_SIZE)
        total = total + (space["decode"](high[part], rows[part]) - space["decode"](low[part], rows[part])).sum(axis=0)
    return total / len(rows)


def correlation_effect(space, adata, direction):
    """Pearson correlation of every gene's observed expression (adata.X) with the cells' position along the direction."""
    rows = direction["rows"]
    unit = np.asarray(direction["move"]) / max(np.linalg.norm(direction["move"]), 1e-12)
    position = torch.tensor(space["latent"][rows] @ unit, dtype=torch.float64)
    expression = torch.tensor(dense(adata[:, space["genes"]].X[rows]), dtype=torch.float64)
    position = position - position.mean()
    expression = expression - expression.mean(dim=0)
    covariance = position @ expression
    scale = position.norm() * expression.norm(dim=0)
    return torch.where(scale > 0, covariance / scale, torch.zeros_like(scale)).numpy()


def driver_table(space, adata, directions):
    """One row per direction and gene: decoder effect and correlation, with the gene's rank by decoder effect."""
    tables = []
    for direction in directions:
        table = pd.DataFrame(dict(gene=space["genes"], decoder_effect=decoder_effect(space, direction),
                                  correlation=correlation_effect(space, adata, direction)))
        table["rank"] = table["decoder_effect"].rank(ascending=False).astype(int)
        for column in ["species", "outcome", "cell_type"]:
            table.insert(0, column, direction.get(column, ""))
        table.insert(0, "kind", direction["kind"])
        table.insert(0, "direction", direction["name"])
        table.insert(0, "model", space["name"])
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def top_genes(drivers, number=TOP_GENES):
    """The genes with the largest positive and negative decoder effect of every model and direction."""
    rows = []
    for (model, direction), table in drivers.groupby(["model", "direction"], sort=False):
        ordered = table.sort_values("decoder_effect", ascending=False)
        rows.append(dict(model=model, direction=direction,
                         up=", ".join(ordered["gene"].head(number)),
                         down=", ".join(ordered["gene"].tail(number)[::-1])))
    return pd.DataFrame(rows)


def agreement(drivers, number=OVERLAP_GENES):
    """How well the correlation check agrees with the decoder ranking, per model and direction:
    Spearman correlation over all genes, and the share of the top genes (by absolute value) found by both."""
    rows = []
    for (model, direction), table in drivers.groupby(["model", "direction"], sort=False):
        top_decoder = set(table["gene"][table["decoder_effect"].abs().nlargest(number).index])
        top_correlation = set(table["gene"][table["correlation"].abs().nlargest(number).index])
        rows.append(dict(model=model, direction=direction, kind=table["kind"].iloc[0],
                         spearman=table["decoder_effect"].corr(table["correlation"], method="spearman"),
                         top_overlap=len(top_decoder & top_correlation) / number))
    return pd.DataFrame(rows)


def difference_table(drivers, first, second, name):
    """Decoder effect of the `first` directions minus the `second` directions, matched by model and cell type.
    first and second are (species, outcome), e.g. ("zebrafish", "regenerating") and ("mouse", "regenerating")."""
    def pick(species, outcome):
        chosen = drivers[(drivers["kind"] == "shift") & (drivers["species"] == species) & (drivers["outcome"] == outcome)]
        return chosen.set_index(["model", "cell_type", "gene"])["decoder_effect"]
    difference = (pick(*first) - pick(*second)).dropna().rename("decoder_effect").reset_index()
    difference["direction"] = name + " " + difference["cell_type"]
    difference["kind"] = "difference"
    difference["rank"] = difference.groupby(["model", "direction"])["decoder_effect"].rank(ascending=False).astype(int)
    return difference


# ---------------- gene categories ----------------
def hallmark_sets():
    """MSigDB Hallmark sets with mouse gene names (saved by the gene-program step; upper case)."""
    sets = json.loads(HALLMARK_FILE.read_text())
    return {name: [gene.upper() for gene in genes] for name, genes in sets.items()}


def gene_set_table(drivers, sets=None, permutations=GSEA_PERMUTATIONS, seed=0):
    """Preranked GSEA on the decoder effect of every model and direction. One row per direction and gene set."""
    import gseapy
    sets = sets or hallmark_sets()
    rows = []
    for (model, direction), table in drivers.groupby(["model", "direction"], sort=False):
        ranking = pd.Series(table["decoder_effect"].to_numpy(), index=table["gene"].str.upper())
        ranking = ranking[~ranking.index.duplicated()].sort_values(ascending=False)
        result = gseapy.prerank(rnk=ranking, gene_sets=sets, permutation_num=permutations, min_size=MIN_GENES_PER_SET,
                                max_size=1000, seed=seed, threads=1, outdir=None, verbose=False).res2d
        for _, row in result.iterrows():
            rows.append(dict(model=model, direction=direction, gene_set=row["Term"], nes=float(row["NES"]),
                             fdr=float(row["FDR q-val"]), leading_genes=row["Lead_genes"]))
    return pd.DataFrame(rows)


# ---------------- figures ----------------
def save_figure(figure, file_path):
    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file_path, dpi=200, bbox_inches="tight")


def plot_top_genes(drivers, direction, number=TOP_GENES, file_path=None):
    """One panel per model: the genes with the largest positive and negative decoder effect for one direction."""
    chosen = drivers[drivers["direction"] == direction]
    models = list(chosen["model"].drop_duplicates())
    figure, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 0.22 * 2 * number + 1.2), squeeze=False)
    for axis, model in zip(axes[0], models):
        table = chosen[chosen["model"] == model].sort_values("decoder_effect")
        shown = pd.concat([table.head(number), table.tail(number)])
        colors = np.where(shown["decoder_effect"] > 0, "#c8632b", "#2f6fbf")
        axis.barh(range(len(shown)), shown["decoder_effect"], color=colors)
        axis.set_yticks(range(len(shown)), shown["gene"], fontsize=7)
        axis.axvline(0, color="black", linewidth=0.6)
        axis.set_title(model, fontsize=9)
        axis.set_xlabel("decoded change (log expression)", fontsize=8)
    figure.suptitle(direction, x=0.01, ha="left", fontsize=10)
    figure.tight_layout()
    save_figure(figure, file_path)
    return figure


def plot_gene_sets(gene_sets, directions=None, number_of_sets=15, file_path=None, title="Gene sets driving each direction"):
    """Heatmap of GSEA NES (directions x gene sets), one panel per model, stacked; dots mark FDR < 0.05.
    The colour bar has its own axis on the right, so it never covers a panel."""
    table = gene_sets if directions is None else gene_sets[gene_sets["direction"].isin(directions)]
    models = list(table["model"].drop_duplicates())
    strongest = table.groupby("gene_set")["nes"].apply(lambda values: values.abs().mean())
    shown_sets = list(strongest.sort_values(ascending=False).index[:number_of_sets])
    shown_directions = list(table["direction"].drop_duplicates())
    limit = max(float(table["nes"].abs().max()), 1.0)
    panel_height = 0.25 * len(shown_directions) + 0.5
    figure, axes = plt.subplots(len(models), 2, figsize=(0.35 * len(shown_sets) + 5, panel_height * len(models) + 2.5),
                                gridspec_kw=dict(width_ratios=[1, 0.03]), squeeze=False)
    for number, model in enumerate(models):
        axis = axes[number][0]
        chosen = table[table["model"] == model]
        wide = chosen.pivot(index="direction", columns="gene_set", values="nes").reindex(index=shown_directions,
                                                                                          columns=shown_sets)
        significant = chosen.pivot(index="direction", columns="gene_set", values="fdr").reindex(
            index=shown_directions, columns=shown_sets) < 0.05
        image = axis.imshow(wide.to_numpy(dtype=float), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        rows, columns = np.where(significant.to_numpy())
        axis.scatter(columns, rows, s=6, color="black")
        axis.set_yticks(range(len(shown_directions)), shown_directions, fontsize=7)
        last = number == len(models) - 1
        axis.set_xticks(range(len(shown_sets)), shown_sets if last else [], rotation=90, fontsize=7)
        axis.set_title(model, fontsize=9, loc="left")
        if number > 0:
            axes[number][1].axis("off")
    figure.colorbar(image, cax=axes[0][1], label="GSEA NES")
    figure.suptitle(title + " (dots: FDR < 0.05)", x=0.01, ha="left", fontsize=10)
    figure.tight_layout()
    save_figure(figure, file_path)
    return figure


def plot_agreement(agreements, file_path=None):
    """Spearman correlation between the decoder and correlation rankings, per model and kind of direction."""
    summary = agreements.groupby(["model", "kind"], sort=False)["spearman"].median().unstack("kind")
    figure, axis = plt.subplots(figsize=(1.0 * len(summary) + 3.5, 3.5))
    summary.plot.bar(ax=axis, width=0.75, color=["#2f6fbf", "#c8632b", "#2a9d55"][:summary.shape[1]])
    axis.set_ylabel("median Spearman, decoder vs correlation")
    axis.set_xlabel("")
    axis.set_ylim(-1, 1)
    axis.axhline(0, color="black", linewidth=0.6)
    axis.tick_params(axis="x", rotation=30)
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    figure.tight_layout()
    save_figure(figure, file_path)
    return figure
