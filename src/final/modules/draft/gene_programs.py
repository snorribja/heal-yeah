"""DRAFT step 6 (question 2): which gene programs change after injury, per cell type.

Not part of run_pipeline.ipynb yet; used by run_pipeline_draft.ipynb. Results go to outputs/draft/gene_programs/.

For every study, outcome, phase and cell type (the groups of injury_response.activation_table):
    observed   average injured sample minus average uninjured sample, log-normalised expression per gene
    scGen      decoded change: decode(uninjured cells + injury shift) - decode(uninjured cells)
    Discover   the same in its shared space z, keeping each cell's own w
Each gene change is turned into gene-set scores with the MSigDB Hallmark sets (mouse genes, from Enrichr through
gseapy, saved once to data/reference/hallmark_mouse.json): the average change of the set's genes, in standard
errors above the average change of all genes. Then:
    - how well each model's decoded scores match the observed scores (Pearson r per group);
    - the observed scores per condition (zebrafish regenerating, mouse regenerating, mouse scarring);
    - regeneration-specific sets: mouse regenerating minus mouse scarring, and zebrafish minus mouse regenerating.

Usage (after injury_response.run):
    import gene_programs
    programs = gene_programs.run(result)
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import preprocess_data
import scGen

# ---------------- settings ----------------
HALLMARK_LIBRARY = "MSigDB_Hallmark_2020"
HALLMARK_FILE = preprocess_data.REPOSITORY / "data" / "reference" / "hallmark_mouse.json"
MIN_GENES_PER_SET = 10        # a set needs this many of its genes among the model genes
TOP_SETS = 20                 # sets shown in the heatmaps
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "draft" / "gene_programs"
CONDITIONS = ["zebrafish_regenerating", "mouse_regenerating", "mouse_scarring"]


# ---------------- gene sets ----------------
def hallmark_sets():
    """Hallmark gene sets with mouse gene names (downloaded once, then read from disk)."""
    if not HALLMARK_FILE.exists():
        import gseapy
        print("Downloading", HALLMARK_LIBRARY)
        sets = gseapy.get_library(name=HALLMARK_LIBRARY, organism="Mouse")
        HALLMARK_FILE.parent.mkdir(parents=True, exist_ok=True)
        HALLMARK_FILE.write_text(json.dumps(sets, indent=1))
    return json.loads(HALLMARK_FILE.read_text())


def set_scores(changes, genes, sets):
    """changes: groups x genes. Score = (average change of the set's genes - average of all genes) / standard error."""
    gene_position = {gene.upper(): number for number, gene in enumerate(genes)}
    all_mean = changes.mean(axis=1)
    all_sd = changes.std(axis=1)
    scores = {}
    for set_name, set_genes in sets.items():
        positions = [gene_position[gene.upper()] for gene in set_genes if gene.upper() in gene_position]
        if len(positions) < MIN_GENES_PER_SET:
            continue
        scores[set_name] = (changes[:, positions].mean(axis=1) - all_mean) / (all_sd / np.sqrt(len(positions)))
    return pd.DataFrame(scores)


# ---------------- gene changes per group ----------------
def group_masks(obs, study, outcome, phase, cell_type):
    """Injured cells of one group and the uninjured cells they are compared with (as in scGen.activation_table)."""
    injured_all = obs["injured"].astype(bool).to_numpy()
    injured = (injured_all & (obs["study"] == study).to_numpy() & (obs["outcome"] == outcome).to_numpy()
               & (obs["phase"] == phase).to_numpy() & (obs["cell_type"] == cell_type).to_numpy())
    groups = obs["group"][injured].unique()
    uninjured = (~injured_all & (obs["study"] == study).to_numpy() & (obs["cell_type"] == cell_type).to_numpy()
                 & obs["group"].isin(groups).to_numpy())
    return injured, uninjured


def sample_average(values, samples):
    return pd.DataFrame(values).groupby(np.asarray(samples)).mean().mean().to_numpy()


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def decode_scgen_or_pca(model, latent):
    return model.decode(latent)


def decode_discover(model, shared, specific):
    return np.log1p(model.decode(shared, specific) * 1e4)


def gene_changes(result, groups):
    """observed / scGen / Discover gene changes (groups x genes) for the rows of groups."""
    adata, models, latents = result["adata"], result["models"], result["latents"]
    shared, specific = models["Discover"].encode_all(adata)
    changes = {"observed": [], "scGen": [], "Discover": []}
    for _, row in groups.iterrows():
        injured, uninjured = group_masks(adata.obs, row["study"], row["outcome"], row["phase"], row["cell_type"])
        changes["observed"].append(sample_average(dense(adata.X[injured]), adata.obs["sample"][injured])
                                   - sample_average(dense(adata.X[uninjured]), adata.obs["sample"][uninjured]))
        both = injured | uninjured
        shift = scGen.injury_shift(latents["scGen"][both], adata.obs[both])
        scgen_model = models["scGen"][row["species"]]
        before = decode_scgen_or_pca(scgen_model, latents["scGen"][uninjured])
        after = decode_scgen_or_pca(scgen_model, latents["scGen"][uninjured] + shift)
        changes["scGen"].append((after - before).mean(axis=0))
        shift = scGen.injury_shift(shared[both], adata.obs[both])
        before = decode_discover(models["Discover"], shared[uninjured], specific[uninjured])
        after = decode_discover(models["Discover"], shared[uninjured] + shift, specific[uninjured])
        changes["Discover"].append((after - before).mean(axis=0))
    return {name: np.vstack(values) for name, values in changes.items()}


# ---------------- figures ----------------
def plot_scores(table, title, file_path, color_limit=None):
    """Heatmap: gene sets (rows) x columns of table."""
    values = table.to_numpy(dtype=float)
    if color_limit is None:
        color_limit = np.nanpercentile(np.abs(values), 98) if np.isfinite(values).any() else 1
    figure, axis = plt.subplots(figsize=(0.55 * table.shape[1] + 5, 0.32 * table.shape[0] + 2))
    image = axis.imshow(values, cmap="RdBu_r", vmin=-color_limit, vmax=color_limit, aspect="auto")
    axis.set_xticks(range(table.shape[1]), table.columns, rotation=90, fontsize=7.5)
    axis.set_yticks(range(table.shape[0]), [name.replace("_", " ") for name in table.index], fontsize=7.5)
    figure.colorbar(image, ax=axis, fraction=0.04, pad=0.02, label="set score (standard errors)")
    axis.set_title(title, loc="left", fontweight="bold", fontsize=9)
    scGen.save_figure(figure, file_path)
    return figure


# ---------------- run ----------------
def run(result):
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    adata = result["adata"]
    groups = result["activations"]["scGen"][["species", "study", "outcome", "phase", "cell_type"]].copy()
    groups["condition"] = groups["species"] + "_" + groups["outcome"]
    groups = groups.reset_index(drop=True)
    sets = hallmark_sets()
    changes = gene_changes(result, groups)

    scores = {}
    for name, values in changes.items():
        scores[name] = pd.concat([groups, set_scores(values, list(adata.var_names), sets)], axis=1)
        scores[name].to_csv(OUTPUT_FOLDER / f"set_scores_{name}.csv", index=False)
    set_names = [column for column in scores["observed"].columns if column not in groups.columns]

    # 1. do the decoded changes match the observed ones?
    agreement = groups.copy()
    for name in ["scGen", "Discover"]:
        agreement[f"{name}_gene_r"] = [float(np.corrcoef(changes[name][row], changes["observed"][row])[0, 1])
                                       for row in range(len(groups))]
        agreement[f"{name}_set_r"] = [float(np.corrcoef(scores[name].loc[row, set_names].astype(float),
                                                        scores["observed"].loc[row, set_names].astype(float))[0, 1])
                                      for row in range(len(groups))]
    agreement.to_csv(OUTPUT_FOLDER / "decoded_vs_observed.csv", index=False)

    # 2. observed set scores per condition and cell type (average over studies and phases)
    by_condition = {}
    for name in ["observed", "scGen", "Discover"]:
        average = scores[name].groupby(["cell_type", "condition"])[set_names].mean()
        by_condition[name] = average
        average.to_csv(OUTPUT_FOLDER / f"set_scores_by_condition_{name}.csv")
    observed = by_condition["observed"]
    top = observed.abs().mean().sort_values(ascending=False).index[:TOP_SETS]
    table = observed[top].T
    table.columns = [f"{cell_type} | {condition.replace('_', ' ')}" for cell_type, condition in table.columns]
    plot_scores(table, "Observed gene-set changes after injury (Hallmark), per cell type and condition",
                OUTPUT_FOLDER / "figures" / "observed_set_scores.png")
    plt.close("all")

    # 3. regeneration-specific sets, per cell type found in the conditions being compared
    differences = []
    for cell_type in observed.index.get_level_values("cell_type").unique():
        present = observed.loc[cell_type]
        for difference, (first, second) in {"mouse regenerating - scarring": ("mouse_regenerating", "mouse_scarring"),
                                            "zebrafish - mouse regenerating": ("zebrafish_regenerating", "mouse_regenerating")}.items():
            if first in present.index and second in present.index:
                differences.append((present.loc[first] - present.loc[second]).rename(f"{cell_type} | {difference}"))
    if differences:
        differences = pd.concat(differences, axis=1)
        differences.to_csv(OUTPUT_FOLDER / "set_score_differences.csv")
        top = differences.abs().mean(axis=1).sort_values(ascending=False).index[:TOP_SETS]
        plot_scores(differences.loc[top], "Regeneration-specific gene sets (observed): differences of set scores",
                    OUTPUT_FOLDER / "figures" / "set_score_differences.png")
        plt.close("all")
    print("Saved to", OUTPUT_FOLDER)
    return dict(groups=groups, changes=changes, scores=scores, agreement=agreement, by_condition=by_condition,
                differences=differences)
