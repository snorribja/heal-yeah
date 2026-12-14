"""Pooled scCODA log2 change plot (poster Fig. 2 style), pooled over three reference cell types.

scCODA can only estimate changes relative to one reference cell type, and the choice can change the answer.
Here the pooled model (zebrafish regenerating, mouse regenerating, mouse scarring, each injured vs its own
uninjured samples) is fitted three times, once per reference, and the three fits are pooled:
    log2 change  = mean of the three fits' scCODA log2 changes (a fit gives 0 when the change is not credible)
    89% interval = highest density interval of the pooled MCMC draws of all three fits
    confident    = credible in every fit where the cell type is not the reference, and the interval leaves out 0
A fit never gives a change for its own reference, so that cell type is pooled over the other two fits only.

Reference cell types are chosen from the counts (choose_three_references):
    1. found in every sample (or the fewest samples without it)
    2. abundant: at least MIN_MEAN_PERCENT of the cells on average
    3. not a type we expect to respond to injury (immune cells recruited to wounds, wound keratinocytes)
    4. the most stable share across samples (lowest coefficient of variation)
If fewer than three types pass, the most abundant remaining types fill the list.
On the pooled counts (2026-12-11) this picks fibroblast, endothelial and mural.

Run from src/milestone3/tests/ in the huanglab env:
    python make_sccoda_three_references.py              # fits (3 fits, about 15 min each), then plots
    python make_sccoda_three_references.py --replot     # only redraws the figure from the saved tables
"""
import sys
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append("../modules")
import preprocess_data
import scCODA

OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "cell_type_growth" / "pooled" / "three_references"
FIGURE_FOLDER = preprocess_data.RESULTS_FOLDER / "report_figures"
NUMBER_OF_REFERENCES = 3
MIN_MEAN_PERCENT = 2.0
EXPECTED_TO_CHANGE = ["macrophage", "neutrophil", "t_nk_cell", "b_cell", "dendritic_cell", "erythroid",
                      "basal_keratinocyte", "suprabasal_keratinocyte", "blastema_progenitor"]
INTERVAL = 0.89

ARMS = [("zebrafish_regenerating", "Zebrafish regenerating", "#2a9d55"),
        ("mouse_regenerating", "Mouse regenerating", "#2f6fbf"),
        ("mouse_scarring", "Mouse scarring", "#c8632b")]
TISSUE_MARKERS = {"heart": "o", "fin": "^", "digit_tip": "^", "skin": "s"}


# ---------------- choosing the references ----------------
def reference_candidates(counts):
    """One row per cell type with the numbers used to choose the references."""
    shares = counts.div(counts.sum(axis=1), axis=0)
    cell_types = [cell_type for cell_type in counts.columns if cell_type != "other"]
    table = pd.DataFrame(dict(samples_without=(counts[cell_types] == 0).sum(),
                              mean_percent=100 * shares[cell_types].mean(),
                              variation=shares[cell_types].std() / shares[cell_types].mean()))
    table["expected_to_change"] = table.index.isin(EXPECTED_TO_CHANGE)
    table["abundant"] = table["mean_percent"] >= MIN_MEAN_PERCENT
    return table.sort_values(["samples_without", "variation"])


def choose_three_references(counts):
    table = reference_candidates(counts)
    preferred = table[table["abundant"] & ~table["expected_to_change"]]
    references = list(preferred.index[:NUMBER_OF_REFERENCES])
    if len(references) < NUMBER_OF_REFERENCES:                 # fall back to the most abundant types
        rest = table.drop(index=references).sort_values("mean_percent", ascending=False)
        references += list(rest.index[:NUMBER_OF_REFERENCES - len(references)])
    table["chosen"] = table.index.isin(references)
    return references, table


# ---------------- one fit ----------------
def highest_density_interval(values, probability=INTERVAL):
    values = np.sort(values)
    width = int(np.ceil(probability * len(values)))
    best = np.argmin(values[width - 1:] - values[: len(values) - width + 1])
    return values[best], values[best + width - 1]


def fit_one_reference(counts, covariates, reference):
    """scCODA as in scCODA.fit_sccoda. Returns its summary table and every draw of the effects (log2)."""
    import anndata as ad
    import pertpy

    adata = ad.AnnData(X=counts.to_numpy(dtype=np.float32), obs=covariates.copy(),
                       var=pd.DataFrame(index=counts.columns.astype(str)))
    adata.obs.index = adata.obs.index.astype(str)
    adata.obs.index.name = None
    model = pertpy.tl.Sccoda()
    data = model.load(adata, type="sample_level")
    data = model.prepare(data, modality_key="coda", formula=" + ".join(covariates.columns),
                         reference_cell_type=reference)
    model.run_nuts(data, modality_key="coda", num_samples=scCODA.NUM_SAMPLES, num_warmup=scCODA.NUM_WARMUP,
                   rng_key=scCODA.SEED)
    model.set_fdr(data, modality_key="coda", est_fdr=scCODA.FDR)
    parameters = data["coda"].uns["scCODA_params"]
    acceptance_rate = float(np.mean(parameters["mcmc"]["acceptance_rate"]))
    draws = np.array(parameters["mcmc"]["samples"]["beta"]) / np.log(2)      # (draws, covariates, cell types)

    rows = []
    for key in data["coda"].varm.keys():
        if not key.startswith("effect_df_"):
            continue
        for cell_type, effect in data["coda"].varm[key].iterrows():
            rows.append(dict(comparison=key[len("effect_df_"):], cell_type=cell_type, reference=reference,
                             sccoda_log2_change=effect["Final Parameter"] / np.log(2),
                             inclusion_probability=effect["Inclusion probability"],
                             credible=bool(effect["Final Parameter"] != 0), acceptance_rate=acceptance_rate))
    return pd.DataFrame(rows), draws, list(parameters["covariate_names"])


# ---------------- all three fits, pooled ----------------
def run(accessions=preprocess_data.ACCESSIONS):
    design = scCODA.read_all_designs(accessions)
    counts = scCODA.count_all_cells(accessions, design)
    covariates = scCODA.keep_usable(scCODA.condition_covariates(design))
    references, candidates = choose_three_references(counts)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(OUTPUT_FOLDER / "reference_candidates.csv")
    print(f"pooled: {len(counts)} samples; references {references}")
    print(candidates.round(3).to_string())

    fits, pooled_draws = [], {}
    for reference in references:
        print(f"fitting scCODA with reference {reference} ...")
        table, draws, covariate_names = fit_one_reference(counts, covariates, reference)
        print(f"  acceptance rate {table['acceptance_rate'].iloc[0]:.2f}")
        fits.append(table)
        for arm, _, _ in ARMS:
            arm_index = covariate_names.index(arm)
            for type_index, cell_type in enumerate(counts.columns):
                if cell_type != reference:
                    pooled_draws.setdefault((arm, cell_type), []).append(draws[:, arm_index, type_index])
    fits = pd.concat(fits, ignore_index=True)
    fits.to_csv(OUTPUT_FOLDER / "fits_per_reference.csv", index=False)

    rows = []
    for (arm, cell_type), draw_list in pooled_draws.items():
        in_arm = fits[(fits["comparison"] == arm) & (fits["cell_type"] == cell_type) & (fits["reference"] != cell_type)]
        lower, upper = highest_density_interval(np.concatenate(draw_list))
        credible_everywhere = bool(in_arm["credible"].all())
        rows.append(dict(comparison=arm, cell_type=cell_type, log2_change=in_arm["sccoda_log2_change"].mean(),
                         lower_89=lower, upper_89=upper, fits_used=len(in_arm),
                         credible_fits=int(in_arm["credible"].sum()),
                         confident=credible_everywhere and (lower > 0 or upper < 0),
                         is_reference=cell_type in references))
    pooled = pd.DataFrame(rows)
    pooled.to_csv(OUTPUT_FOLDER / "pooled_three_references.csv", index=False)
    (OUTPUT_FOLDER / "settings.json").write_text(json.dumps(dict(references=references, accessions=list(accessions),
                                                                 min_mean_percent=MIN_MEAN_PERCENT,
                                                                 expected_to_change=EXPECTED_TO_CHANGE), indent=1))
    return pooled


# ---------------- figure (poster Fig. 2 style) ----------------
def plot(pooled, file_name="sccoda_pooled_three_references.png"):
    pooled = pooled[pooled["cell_type"] != "other"]
    references = sorted(pooled.loc[pooled["is_reference"], "cell_type"].unique())
    cell_types = sorted(pooled["cell_type"].unique())
    row_of = {name: row for row, name in enumerate(cell_types)}
    study_file = preprocess_data.RESULTS_FOLDER / "cell_type_growth" / "pooled" / "study_vs_pooled.csv"
    studies = pd.read_csv(study_file) if study_file.exists() else pd.DataFrame()

    largest = pooled[["lower_89", "upper_89"]].abs().max().max()
    limit = max(3.6, float(np.ceil(largest * 2) / 2) + 0.2)
    figure, axes = plt.subplots(1, 3, figsize=(11, 5.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, (arm, title, color) in zip(axes, ARMS):
        axis.axvline(0, color="#999999", linewidth=1)
        for _, row in pooled[pooled["comparison"] == arm].iterrows():
            y, change = row_of[row["cell_type"]], row["log2_change"]
            axis.plot([row["lower_89"], row["upper_89"]], [y, y], color=color, linewidth=1, zorder=2)
            axis.plot([row["lower_89"]] * 2, [y - 0.15, y + 0.15], color=color, linewidth=1)
            axis.plot([row["upper_89"]] * 2, [y - 0.15, y + 0.15], color=color, linewidth=1)
            axis.plot(change, y, "o", color=color, markersize=6, zorder=3,
                      markerfacecolor=color if row["confident"] else "white")
        if len(studies):
            in_arm = studies[(studies["comparison"] == arm) & (studies["sccoda_log2_change_study"] != 0)
                             & studies["cell_type"].isin(cell_types)]
            for _, row in in_arm.iterrows():
                axis.scatter(row["sccoda_log2_change_study"], row_of[row["cell_type"]] + 0.28,
                             marker=TISSUE_MARKERS.get(row["tissue"], "o"), s=22, color=color, alpha=0.45,
                             linewidths=0, zorder=2)
        axis.set_title(title, fontsize=10, fontweight="bold", color=color)
        axis.set_xlim(-limit, limit)
        axis.grid(axis="x", color="#eeeeee")
        axis.set_axisbelow(True)
        axis.set_xlabel("scCODA log2 change\n(injured vs uninjured)", fontsize=9)
    labels = [name.replace("_", " ") + (" *" if name in references else "") for name in cell_types]
    axes[0].set_yticks(range(len(cell_types)), labels, fontsize=9)
    axes[0].invert_yaxis()

    handles = [plt.Line2D([], [], marker="o", color="#555555", linewidth=2,
                          label="pooled over 3 references, 89% interval"),
               plt.Line2D([], [], marker="o", color="#555555", markerfacecolor="white", linewidth=2,
                          label="not confident"),
               plt.Line2D([], [], marker="o", linestyle="", color="#999999", alpha=0.6, label="heart"),
               plt.Line2D([], [], marker="^", linestyle="", color="#999999", alpha=0.6, label="fin / digit tip"),
               plt.Line2D([], [], marker="s", linestyle="", color="#999999", alpha=0.6, label="skin")]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, fontsize=8.5)
    figure.text(0.5, -0.1, "* reference cell type in one of the three fits: " + ", ".join(
        name.replace("_", " ") for name in references), ha="center", fontsize=8.5)
    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_FOLDER / file_name, dpi=200, bbox_inches="tight")
    print(f"saved {FIGURE_FOLDER / file_name}")
    return figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot", action="store_true")
    arguments = parser.parse_args()
    if arguments.replot:
        table = pd.read_csv(OUTPUT_FOLDER / "pooled_three_references.csv")
    else:
        table = run()
    plot(table)
