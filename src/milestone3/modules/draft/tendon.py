"""DRAFT: the held-out Huang lab tendon data (mouse), embedded with the models trained on the 6 public studies.

Not part of run_pipeline.ipynb; used by run_pipeline_draft_tendon.ipynb. Results go to outputs/draft/tendon/.

The 8 tendon samples (one sample per group):
    B6 neonatal  uninjured, 3 dpi, 14 dpi
    B6 adult     uninjured, 3 dpi, 14 dpi
    MRL/MpJ      uninjured, 14 dpi
Prediction to test: neonatal and MRL tendons (which heal better) shift like the public mouse regenerating
studies, adult tendons like the public mouse scarring studies.

Steps:
    1. load the samples (read only), the same QC as preprocess_data, cells kept per sample
    2. cell types with the mouse marker panel (tendon cells such as tenocytes come out as "fibroblast")
    3. the 9,583 matched genes; embed with scGen, PCA and Discover fitted on the public studies (NOT refitted on
       tendon). The fitted models are saved once under data/models/ (not tracked by Git) and reloaded after that.
    4. per cell type and arm: injury shift and activation A against the strain's own uninjured sample, and the
       cosine of that shift with the public mouse regenerating and scarring directions (and, in Discover's shared
       space only, with zebrafish regenerating)
    5. scCODA on the cell-type mix: descriptive only, one sample per group
    6. figures

The tendon data is private: nothing per cell is written to disk, only summary tables and figures.

Usage:
    import tendon
    result = tendon.run()
"""
import json
import time
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import torch
import matplotlib.pyplot as plt
from matplotlib import gridspec
from scipy import io, sparse

import preprocess_data
import match_genes
import label_cell_types
import scCODA
import scGen
import discover
import pca
import injury_response

# ---------------- settings ----------------
DATA_FOLDER = Path("/Users/alexandershih/Library/CloudStorage/OneDrive-ColumbiaUniversityIrvingMedicalCenter/"
                   "Classes/STAT 4243GU - AI and Apps/STAT 4243 Project/data/Huang Lab scRNA-seq/VA001-008 counts")
# sample: (strain group, days after injury)
SAMPLES = {
    "VA001": ("B6 neonatal", 0), "VA002": ("B6 neonatal", 3), "VA006": ("B6 neonatal", 14),
    "VA003": ("B6 adult", 0), "VA004": ("B6 adult", 3), "VA007": ("B6 adult", 14),
    "VA005": ("MRL", 0), "VA008": ("MRL", 14),
}
GROUPS = ["B6 neonatal", "B6 adult", "MRL"]
ARMS = ["B6 neonatal 3 dpi", "B6 neonatal 14 dpi", "B6 adult 3 dpi", "B6 adult 14 dpi", "MRL 14 dpi"]
SAMPLE_NAMES = {sample: f"{group} {days} dpi" if days else f"{group} uninjured" for sample, (group, days) in SAMPLES.items()}
ARM_ORDER = ["B6 neonatal uninjured", "B6 neonatal 3 dpi", "B6 neonatal 14 dpi", "B6 adult uninjured", "B6 adult 3 dpi",
             "B6 adult 14 dpi", "MRL uninjured", "MRL 14 dpi"]
EXPECTED = {"B6 neonatal": "regenerating", "MRL": "regenerating", "B6 adult": "scarring"}
EXAMPLE_CELL_TYPE = "fibroblast"
ALL_CELLS = "all cells"
MODELS = ["scGen", "PCA", "Discover"]
# Scrublet is not reliable on very small samples (VA003 B6 adult uninjured, VA005 MRL uninjured), so their doublet
# filter is skipped; the min-genes and mitochondrial thresholds stay the same.
MIN_CELLS_FOR_DOUBLET_FILTER = 500        # cells before QC
# a cell type needs scGen.MIN_CELLS (20) cells in both samples; against a small uninjured baseline this many is enough
MIN_BASELINE_CELLS_SMALL_SAMPLE = 10
MODEL_FOLDER = preprocess_data.REPOSITORY / "data" / "models" / "public_six_studies"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "draft" / "tendon"


# ---------------- 1. load and QC ----------------
def read_sample(sample):
    """One 10x sample (matrix.mtx.gz, features.tsv.gz, barcodes.tsv.gz), gene expression features only."""
    folder = DATA_FOLDER / sample
    with gzip.open(folder / "matrix.mtx.gz", "rb") as file:
        counts = sparse.csr_matrix(io.mmread(file).T, dtype=np.float32)
    features = pd.read_csv(folder / "features.tsv.gz", sep="\t", header=None, names=["gene_ids", "symbol", "type"])
    barcodes = pd.read_csv(folder / "barcodes.tsv.gz", sep="\t", header=None)[0]
    keep = (features["type"] == "Gene Expression").to_numpy()
    adata = ad.AnnData(X=counts[:, keep], obs=pd.DataFrame(index=(sample + "_" + barcodes.astype(str)).rename(None).values),
                       var=pd.DataFrame({"gene_ids": features.loc[keep, "gene_ids"].values},
                                        index=features.loc[keep, "symbol"].values))
    adata.var_names_make_unique()
    adata.obs["sample"] = sample
    return adata


def cell_information(obs):
    group = obs["sample"].map(lambda sample: SAMPLES[sample][0])
    days = obs["sample"].map(lambda sample: SAMPLES[sample][1])
    info = pd.DataFrame(index=obs.index)
    info["species"] = "mouse"
    info["tissue"] = "tendon"
    info["study"] = "tendon"
    info["sample"] = obs["sample"].astype(str)
    info["group"] = group
    info["injured"] = days > 0
    info["days"] = days.astype(float)
    info["outcome"] = np.where(info["injured"], group, "uninjured")
    info["phase"] = [preprocess_data.get_phase(day) if day > 0 else "uninjured" for day in days]
    info["arm"] = obs["sample"].map(SAMPLE_NAMES).values
    return info


def load_and_qc():
    """All 8 samples with the QC of preprocess_data (min genes, max mitochondrial %, Scrublet per sample)."""
    adata = ad.concat([read_sample(sample) for sample in SAMPLES], join="inner", merge="first")
    preprocess_data.add_qc_metrics(adata)
    preprocess_data.add_doublet_scores(adata)
    low_genes = (adata.obs["n_genes_by_counts"] < preprocess_data.MIN_GENES).values
    high_mitochondrial = (adata.obs["pct_counts_mitochondrial"] > preprocess_data.MAX_PERCENT_MITOCHONDRIAL).values
    cells_per_sample = adata.obs["sample"].value_counts()
    small = adata.obs["sample"].map(cells_per_sample).values < MIN_CELLS_FOR_DOUBLET_FILTER
    doublet = adata.obs["is_doublet"].values.astype(bool) & ~small
    keep = ~(low_genes | high_mitochondrial | doublet)
    qc = preprocess_data.qc_summary("tendon", adata, low_genes, high_mitochondrial, doublet, keep)
    qc.insert(2, "arm", qc["sample"].map(SAMPLE_NAMES))
    qc["doublet_filter_skipped"] = qc["cells_before"] < MIN_CELLS_FOR_DOUBLET_FILTER
    qc["doublets_called_but_kept"] = qc["sample"].map(
        pd.Series(adata.obs["is_doublet"].values.astype(bool) & small & ~low_genes & ~high_mitochondrial,
                  index=adata.obs_names).groupby(adata.obs["sample"].values).sum()).astype(int)
    adata = adata[keep].copy()

    result = ad.AnnData(X=adata.X.astype(np.float32), obs=cell_information(adata.obs), var=adata.var[["gene_ids"]].copy())
    result.uns["small_samples"] = list(qc.loc[qc["doublet_filter_skipped"], "sample"])
    result.layers["counts"] = result.X.copy()
    sc.pp.normalize_total(result, target_sum=1e4)
    sc.pp.log1p(result)
    return result, qc


# ---------------- 2. cell types ----------------
def label_cells(adata):
    """Leiden clusters of all tendon cells, each labelled with the mouse marker panel (as label_cell_types does)."""
    panel = pd.read_csv(label_cell_types.MARKER_FOLDER / "mouse_markers.csv")
    label_cell_types.cluster(adata)
    cluster_scores = label_cell_types.score_clusters(adata, panel)
    labels = label_cell_types.assign_labels(cluster_scores, "mouse", "tendon")
    adata.obs["cell_type"] = adata.obs["cluster"].map(labels)

    (OUTPUT_FOLDER / "figures").mkdir(parents=True, exist_ok=True)
    cluster_scores.assign(label=pd.Series(labels), cells=adata.obs["cluster"].value_counts()).rename_axis(
        "cluster").to_csv(OUTPUT_FOLDER / "cluster_scores.csv")
    shown = {cell_type: [gene for gene in markers["gene"] if gene in adata.var_names][:4]
             for cell_type, markers in panel.groupby("cell_type", sort=False)}
    shown = {cell_type: genes for cell_type, genes in shown.items() if genes}
    adata.obs["cluster_label"] = (adata.obs["cluster"] + " " + adata.obs["cell_type"]).astype("category")
    sc.pl.dotplot(adata, shown, groupby="cluster_label", show=False, return_fig=True).savefig(
        OUTPUT_FOLDER / "figures" / "markers_per_cluster.png", dpi=120, bbox_inches="tight")
    plt.close("all")
    adata.obs.drop(columns="cluster_label", inplace=True)

    counts = pd.crosstab(adata.obs["cell_type"], adata.obs["arm"])
    counts = counts[[arm for arm in ARM_ORDER if arm in counts.columns]]
    counts.to_csv(OUTPUT_FOLDER / "cells_per_type_and_sample.csv")
    return counts


# ---------------- 3. matched genes and the public models ----------------
def to_matched_genes(adata):
    """The 9,583 genes of data/matched/ in the same order, re-normalised on them as match_genes does.
    A matched gene that tendon does not measure is set to 0."""
    reference = ad.read_h5ad(next(match_genes.OUTPUT_FOLDER.glob("*_GSE153480.h5ad")), backed="r")
    gene_info = reference.var.copy()
    reference.file.close()
    position = adata.var_names.get_indexer(gene_info.index)          # -1 = not measured in tendon
    found = position >= 0
    choose = sparse.csr_matrix((np.ones(found.sum(), dtype=np.float32), (position[found], np.flatnonzero(found))),
                               shape=(adata.n_vars, len(gene_info)))
    counts = sparse.csr_matrix(adata.layers["counts"] @ choose)
    matched = match_genes.make_matched_study(adata, counts, gene_info)
    matched.uns["small_samples"] = adata.uns.get("small_samples", [])
    print(f"matched genes: {found.sum()} of {len(gene_info)} found in tendon ({(~found).sum()} set to 0)")
    return matched, int((~found).sum())


def model_settings():
    return dict(accessions=list(preprocess_data.ACCESSIONS), max_cells_per_sample=injury_response.MAX_CELLS_PER_SAMPLE,
                number_of_genes=injury_response.NUMBER_OF_GENES, pca_components=injury_response.PCA_COMPONENTS,
                seed=injury_response.SEED)


def save_models(models, folder=MODEL_FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    saved = {"scGen": {}, "PCA": {}}
    for species in ["zebrafish", "mouse"]:
        model = models["scGen"][species]
        saved["scGen"][species] = dict(genes=model.genes, weights=model.network.state_dict())
        model = models["PCA"][species]
        saved["PCA"][species] = dict(genes=model.genes, mean=model.mean, components=model.components,
                                     number_of_components=model.number_of_components)
    model = models["Discover"]
    saved["Discover"] = dict(genes=model.genes, conditions=model.conditions, weights=model.network.state_dict(),
                             adversary_weights=model.adversary.state_dict())
    torch.save(saved, folder / "models.pt")
    (folder / "settings.json").write_text(json.dumps(model_settings(), indent=1))
    print("Saved the fitted models to", folder)


def load_models(folder=MODEL_FOLDER):
    saved = torch.load(folder / "models.pt", weights_only=False)
    models = {"scGen": {}, "PCA": {}}
    for species in ["zebrafish", "mouse"]:
        part = saved["scGen"][species]
        model = scGen.ScGen()
        model.genes = part["genes"]
        model.network = scGen.Network(len(model.genes)).to(scGen.DEVICE)
        model.network.load_state_dict(part["weights"])
        model.network.eval()
        models["scGen"][species] = model
        part = saved["PCA"][species]
        model = pca.PCA(part["number_of_components"])
        model.genes, model.mean, model.components = part["genes"], part["mean"], part["components"]
        models["PCA"][species] = model
    part = saved["Discover"]
    model = discover.Discover()
    model.genes, model.conditions = part["genes"], part["conditions"]
    model.network = discover.Network(len(model.genes), len(model.conditions)).to(discover.DEVICE)
    model.network.load_state_dict(part["weights"])
    model.adversary = discover.Adversary(len(model.genes), len(model.conditions)).to(discover.DEVICE)
    model.adversary.load_state_dict(part["adversary_weights"])
    model.network.eval()
    model.adversary.eval()
    models["Discover"] = model
    print("Loaded the fitted models from", folder)
    return models


def public_models_and_activations():
    """Models fitted on the 6 public studies (exactly as the step-5 draft: same cells, genes and seed), and the
    public activation tables (with shift vectors) in every model's latent space."""
    public = injury_response.load_cells(preprocess_data.ACCESSIONS)
    settings_file = MODEL_FOLDER / "settings.json"
    if (MODEL_FOLDER / "models.pt").exists() and json.loads(settings_file.read_text()) == model_settings():
        models = load_models()
    else:
        models = injury_response.fit_models(public, injury_response.SEED)
        save_models(models)
    latents = injury_response.embed(models, public)
    activations = {}
    for model_name in MODELS:
        cells = public.obs.copy()
        activations[model_name] = scGen.activation_table(latents[model_name], cells)
        everything = cells.assign(cell_type=ALL_CELLS)
        activations[model_name] = pd.concat([activations[model_name],
                                             scGen.activation_table(latents[model_name], everything)], ignore_index=True)
    return models, activations


def check_against_step5(public_activations):
    """Do the saved/refitted models give the same public activations as the step-5 draft run?"""
    rows = []
    keys = ["study", "outcome", "phase", "cell_type"]
    for model_name in MODELS:
        file = injury_response.OUTPUT_FOLDER / model_name / "activation.csv"
        if not file.exists():
            continue
        merged = pd.read_csv(file).merge(public_activations[model_name][keys + ["activation"]], on=keys,
                                         suffixes=("_step5", "_here"))
        rows.append(dict(model=model_name, groups=len(merged),
                         correlation=merged[["activation_step5", "activation_here"]].corr().iloc[0, 1],
                         largest_difference=(merged["activation_step5"] - merged["activation_here"]).abs().max()))
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_FOLDER / "public_activation_vs_step5.csv", index=False)
    return table


def embed_tendon(models, tendon):
    """Tendon is mouse: the mouse scGen and PCA models, and Discover with species = mouse."""
    return {"scGen": models["scGen"]["mouse"].embed(tendon), "PCA": models["PCA"]["mouse"].embed(tendon),
            "Discover": models["Discover"].embed(tendon)}


# ---------------- 4. activation and direction ----------------
def tendon_activations(latents, tendon):
    """Activation per cell type and arm. Injured samples need 20 cells of a type; the uninjured sample also needs 20,
    except a small uninjured sample (doublet filter skipped), which needs MIN_BASELINE_CELLS_SMALL_SAMPLE."""
    small_groups = {SAMPLES[sample][0] for sample in tendon.uns.get("small_samples", [])}
    tables = {}
    minimum = scGen.MIN_CELLS
    scGen.MIN_CELLS = MIN_BASELINE_CELLS_SMALL_SAMPLE
    try:
        for model_name in MODELS:
            cells = tendon.obs.copy()
            table = pd.concat([scGen.activation_table(latents[model_name], cells),
                               scGen.activation_table(latents[model_name], cells.assign(cell_type=ALL_CELLS))],
                              ignore_index=True)
            table["arm"] = [f"{group} {3 if phase == 'early' else 14} dpi" for group, phase in zip(table["outcome"], table["phase"])]
            table["small_baseline"] = table["outcome"].isin(small_groups)
            enough = (table["n_injured_cells"] >= minimum) & (
                (table["n_uninjured_cells"] >= minimum) | table["small_baseline"])
            table["baseline_under_20_cells"] = table["n_uninjured_cells"] < minimum
            tables[model_name] = table[enough].reset_index(drop=True)
    finally:
        scGen.MIN_CELLS = minimum
    return tables


def directions(tendon_table, public_table, model_name):
    """Cosine of each tendon shift (divided by its uninjured SD) with the public average directions of the same cell type."""
    rows = []
    for _, row in tendon_table.iterrows():
        public = public_table[public_table["cell_type"] == row["cell_type"]]
        tendon_direction = row["shift"] / row["spread"]
        result = dict(model=model_name, arm=row["arm"], group=row["outcome"], cell_type=row["cell_type"],
                      expected=EXPECTED[row["outcome"]], activation=row["activation"],
                      uninjured_cells=row["n_uninjured_cells"], injured_cells=row["n_injured_cells"])
        for name, chosen in [("mouse_regenerating", (public["species"] == "mouse") & (public["outcome"] == "regenerating")),
                             ("mouse_scarring", (public["species"] == "mouse") & (public["outcome"] == "scarring")),
                             ("zebrafish_regenerating", public["species"] == "zebrafish")]:
            # scGen and PCA have one latent space per species: zebrafish shifts are not in the mouse space
            if name.startswith("zebrafish") and model_name != "Discover":
                result[f"cosine_{name}"] = np.nan
                continue
            result[f"cosine_{name}"] = (injury_response.cosine(tendon_direction, injury_response.average_direction(public[chosen]))
                                        if chosen.any() else np.nan)
            result[f"public_{name}_groups"] = int(chosen.sum())
        rows.append(result)
    table = pd.DataFrame(rows)
    table["regenerating_minus_scarring"] = table["cosine_mouse_regenerating"] - table["cosine_mouse_scarring"]
    table["closer_to"] = np.where(table["regenerating_minus_scarring"].isna(), "",
                                  np.where(table["regenerating_minus_scarring"] > 0, "regenerating", "scarring"))
    table["matches_prediction"] = np.where(table["closer_to"] == "", "", np.where(table["closer_to"] == table["expected"], "yes", "no"))
    return table


def prediction_summary(direction_table):
    """Per model and arm: how many cell types point closer to the expected public direction."""
    usable = direction_table[(direction_table["closer_to"] != "") & (direction_table["cell_type"] != ALL_CELLS)]
    summary = usable.groupby(["model", "arm", "expected"]).agg(
        cell_types=("cell_type", "size"), closer_to_regenerating=("closer_to", lambda s: int((s == "regenerating").sum())),
        median_regenerating_minus_scarring=("regenerating_minus_scarring", "median")).reset_index()
    everything = direction_table[direction_table["cell_type"] == ALL_CELLS].set_index(["model", "arm"])
    summary["all_cells_regenerating_minus_scarring"] = [everything["regenerating_minus_scarring"].get((m, a), np.nan)
                                                         for m, a in zip(summary["model"], summary["arm"])]
    summary["arm"] = pd.Categorical(summary["arm"], ARMS)
    summary["model"] = pd.Categorical(summary["model"], MODELS)
    return summary.sort_values(["model", "arm"]).reset_index(drop=True)


# ---------------- 5. scCODA (descriptive) ----------------
def run_sccoda(tendon):
    """One fit with all 8 samples: an effect per injured arm, each strain with its own uninjured mix.
    One sample per group, so the results are descriptive only."""
    counts = pd.crosstab(tendon.obs["sample"], tendon.obs["cell_type"])
    rare = [t for t in counts.columns if counts[t].sum() < scCODA.MIN_CELLS_PER_TYPE or t in scCODA.LEFT_OUT_TYPES]
    if rare:
        counts = counts.drop(columns=rare).assign(other=counts[rare].sum(axis=1))
    info = cell_information(pd.DataFrame({"sample": counts.index}, index=counts.index))
    covariates = pd.DataFrame(index=counts.index)
    for arm in ARMS:
        covariates[arm.replace(" ", "_").replace("/", "")] = (info["arm"] == arm).astype(float)
    for group in GROUPS[1:]:
        covariates["group_" + group.replace(" ", "_")] = (info["group"] == group).astype(float)
    references = scCODA.choose_references(counts)

    shares = (counts + scCODA.PSEUDOCOUNT).div((counts + scCODA.PSEUDOCOUNT).sum(axis=1), axis=0)
    rows = []
    for arm in ARMS:
        injured = info.index[info["arm"] == arm]
        uninjured = info.index[(info["group"] == info.loc[injured[0], "group"]) & ~info["injured"]]
        for cell_type in counts.columns:
            if cell_type == "other":
                continue
            rows.append(dict(accession="tendon", comparison=arm.replace(" ", "_"), cell_type=cell_type,
                             n_uninjured_samples=len(uninjured), n_injured_samples=len(injured),
                             percent_uninjured=100 * shares.loc[uninjured, cell_type].mean(),
                             percent_injured=100 * shares.loc[injured, cell_type].mean(),
                             raw_log2_change=np.log2(shares.loc[injured, cell_type].mean() / shares.loc[uninjured, cell_type].mean())))
    raw = pd.DataFrame(rows)
    effects = []
    for reference in references:
        print(f"scCODA with reference {reference} ...")
        effects.append(scCODA.fit_sccoda(counts, covariates, reference).assign(reference=reference))
    effects = pd.concat(effects, ignore_index=True)
    table = scCODA.combine("tendon", raw, effects, references)
    table.insert(0, "note", "descriptive only: one sample per group, no replicates")
    folder = OUTPUT_FOLDER / "sccoda"
    folder.mkdir(parents=True, exist_ok=True)
    counts.to_csv(folder / "cell_counts.csv")
    effects.to_csv(folder / "sccoda_effects.csv", index=False)
    table.to_csv(folder / "growth_table.csv", index=False)
    return table


# ---------------- 6. figures ----------------
def plot_latent_shifts(latents, tendon, cell_type=EXAMPLE_CELL_TYPE):
    """The example cell type in each 14 dpi arm, against its strain's uninjured sample (Figure 3 of Milestone 2)."""
    paths = []
    for model_name in ["scGen", "PCA"]:
        for arm in ARMS:
            group = arm.rsplit(" ", 2)[0]
            chosen = (tendon.obs["arm"].isin([arm, f"{group} uninjured"])).to_numpy()
            path = OUTPUT_FOLDER / "figures" / f"latent_shift_{model_name}_{arm.replace(' ', '_')}_{cell_type}.png"
            try:
                scGen.plot_latent_shift(latents[model_name][chosen], tendon.obs[chosen], cell_type, "tendon", group,
                                        title=f"{model_name} (fitted on the public studies): tendon {arm}, {cell_type}",
                                        file_path=path)
                paths.append(path)
            except ValueError as error:
                print("skipped:", error)
            plt.close("all")
    return paths


def plot_activation(activations, file_path):
    """Activation A per cell type (rows) and arm (columns), one panel per model, each with its own colour bar."""
    cell_types = sorted({t for table in activations.values() for t in table["cell_type"]} - {ALL_CELLS}) + [ALL_CELLS]
    figure = plt.figure(figsize=(15, 0.42 * len(cell_types) + 2.6))
    grid = gridspec.GridSpec(1, 6, width_ratios=[1, 0.05, 1, 0.05, 1, 0.05], wspace=0.55, top=0.80, figure=figure)
    for number, model_name in enumerate(MODELS):
        axis, color_axis = figure.add_subplot(grid[2 * number]), figure.add_subplot(grid[2 * number + 1])
        values = activations[model_name].pivot_table(index="cell_type", columns="arm", values="activation")
        values = values.reindex(index=cell_types, columns=ARMS)
        color_map = plt.get_cmap("Blues").copy()
        color_map.set_bad("#f2f2f2")
        top = np.nanmax(values.values)
        image = axis.imshow(np.ma.masked_invalid(values.values), cmap=color_map, vmin=0, vmax=top, aspect="auto")
        for row in range(len(cell_types)):
            for column in range(len(ARMS)):
                value = values.iat[row, column]
                if not np.isnan(value):
                    axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7,
                              color="white" if value > 0.6 * top else "black")
        axis.set_xticks(range(len(ARMS)), ARMS, rotation=60, ha="right", fontsize=8)
        axis.set_yticks(range(len(cell_types)), cell_types if number == 0 else [], fontsize=8)
        axis.axhline(len(cell_types) - 1.5, color="#555555", linewidth=1)
        axis.set_title(model_name, fontweight="bold")
        figure.colorbar(image, cax=color_axis, label="activation A")
    figure.suptitle("Tendon: activation after injury per cell type and arm, against each strain's own uninjured sample\n"
                    "(models fitted on the 6 public studies; grey = too few cells: 20 per sample, 10 in the small adult and MRL uninjured samples; one sample per group)", fontsize=10)
    scGen.save_figure(figure, file_path)
    plt.close(figure)


def plot_directions(direction_table, model_name, file_path):
    """Cosine of each tendon shift with the public mouse regenerating and scarring directions, and their difference."""
    table = direction_table[direction_table["model"] == model_name]
    cell_types = sorted(set(table["cell_type"]) - {ALL_CELLS}) + [ALL_CELLS]
    panels = [("cosine_mouse_regenerating", "with mouse regenerating"), ("cosine_mouse_scarring", "with mouse scarring"),
              ("regenerating_minus_scarring", "regenerating minus scarring")]
    if model_name == "Discover":
        panels.append(("cosine_zebrafish_regenerating", "with zebrafish regenerating"))
    ratios = [1] * len(panels) + [0.06]
    figure = plt.figure(figsize=(3.4 * len(panels) + 3, 0.42 * len(cell_types) + 3))
    grid = gridspec.GridSpec(1, len(panels) + 1, width_ratios=ratios, wspace=0.12, top=0.80, figure=figure)
    for number, (column, title) in enumerate(panels):
        axis = figure.add_subplot(grid[number])
        values = table.pivot_table(index="cell_type", columns="arm", values=column).reindex(index=cell_types, columns=ARMS)
        color_map = plt.get_cmap("RdBu_r").copy()
        color_map.set_bad("#f2f2f2")
        image = axis.imshow(np.ma.masked_invalid(values.values), cmap=color_map, vmin=-1, vmax=1, aspect="auto")
        for row in range(len(cell_types)):
            for col in range(len(ARMS)):
                value = values.iat[row, col]
                if not np.isnan(value):
                    axis.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                              color="white" if abs(value) > 0.6 else "black")
        axis.set_xticks(range(len(ARMS)), ARMS, rotation=60, ha="right", fontsize=8)
        axis.set_yticks(range(len(cell_types)), cell_types if number == 0 else [], fontsize=8)
        axis.axhline(len(cell_types) - 1.5, color="#555555", linewidth=1)
        axis.set_title(title, fontsize=9, fontweight="bold")
    figure.colorbar(image, cax=figure.add_subplot(grid[-1]), label="cosine (difference panel: colours stop at +-1)")
    figure.suptitle(f"{model_name}: tendon injury shift vs the public average injury directions (same cell type)\n"
                    "prediction: neonatal and MRL closer to regenerating (red difference), adult closer to scarring (blue)",
                    fontsize=10)
    scGen.save_figure(figure, file_path)
    plt.close(figure)


# ---------------- run ----------------
def drop_vectors(table):
    return table.drop(columns=[column for column in ["shift", "spread"] if column in table.columns])


def run():
    start = time.time()
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    (OUTPUT_FOLDER / "figures").mkdir(exist_ok=True)

    print("1. load and QC")
    tendon, qc = load_and_qc()
    qc.to_csv(OUTPUT_FOLDER / "qc_per_sample.csv", index=False)
    print(qc.to_string(index=False))

    print("\n2. cell types")
    cell_counts = label_cells(tendon)
    print(cell_counts.to_string())

    print("\n3. matched genes and the public models")
    tendon, missing_genes = to_matched_genes(tendon)
    models, public_activations = public_models_and_activations()
    check = check_against_step5(public_activations)
    print("public activations vs the step-5 draft run:\n", check.to_string(index=False))
    latents = embed_tendon(models, tendon)

    print("\n4. activation and direction")
    activations = tendon_activations(latents, tendon)
    direction_tables = []
    for model_name in MODELS:
        drop_vectors(activations[model_name]).to_csv(OUTPUT_FOLDER / f"activation_{model_name}.csv", index=False)
        direction_tables.append(directions(activations[model_name], public_activations[model_name], model_name))
    direction_table = pd.concat(direction_tables, ignore_index=True)
    direction_table.to_csv(OUTPUT_FOLDER / "directions.csv", index=False)
    summary = prediction_summary(direction_table)
    summary.to_csv(OUTPUT_FOLDER / "prediction_summary.csv", index=False)
    print(summary.to_string(index=False))

    print("\n6. figures")
    figures = plot_latent_shifts(latents, tendon)
    plot_activation(activations, OUTPUT_FOLDER / "figures" / "activation.png")
    for model_name in MODELS:
        plot_directions(direction_table, model_name, OUTPUT_FOLDER / "figures" / f"directions_{model_name}.png")

    print("\n5. scCODA (descriptive only: one sample per group)")
    try:
        growth = run_sccoda(tendon)
    except Exception as error:
        print("scCODA FAILED:", error)
        growth = None

    minutes = (time.time() - start) / 60
    (OUTPUT_FOLDER / "run_info.json").write_text(json.dumps(dict(
        minutes=round(minutes, 1), cells_kept=int(tendon.n_obs), matched_genes_missing_in_tendon=int(missing_genes),
        models_folder=str(MODEL_FOLDER), note="no per-cell data is saved; scCODA is descriptive (one sample per group)"),
        indent=1))
    print(f"\nDone in {minutes:.0f} min. Saved to", OUTPUT_FOLDER)
    return dict(qc=qc, cell_counts=cell_counts, activations=activations, directions=direction_table,
                summary=summary, growth=growth, check=check)
