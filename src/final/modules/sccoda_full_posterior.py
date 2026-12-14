"""Pooled scCODA changes from the full posterior, without scCODA's spike-and-slab cutoff.

scCODA's own table (scCODA.fit_sccoda) sets every effect whose inclusion probability is below the FDR cutoff to
exactly 0, and its 89% interval only uses the draws where the effect was switched on. Here the pooled condition
model (zebrafish regenerating, mouse regenerating, mouse scarring, each injured vs its own uninjured samples) is
fitted again and every saved MCMC draw is used, switched on or not:
    posterior_mean  = mean of all draws of the effect
    lower_89/upper_89 = 89% highest density interval (HDI) of all draws
    probability_above_zero = share of draws above 0
A second fit with a plain Normal(0, 1) prior on every effect (no spike-and-slab) is there for comparison.

All changes are log2 and relative to the reference cell type (its change is 0 by definition).

    import sccoda_full_posterior
    tables = sccoda_full_posterior.run()          # fits once, then reloads the saved draws
    sccoda_full_posterior.plot(tables["spike_and_slab"], "spike_and_slab")
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import preprocess_data
import scCODA

OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "cell_type_growth" / "pooled" / "full_posterior"
FIGURE_FOLDER = preprocess_data.RESULTS_FOLDER / "report_figures"
INTERVAL = 0.89
NORMAL_PRIOR_SD = 1.0          # prior sd of each effect (natural log scale) in the plain Normal fit
PRIORS = ["spike_and_slab", "normal"]

ARMS = [("zebrafish_regenerating", "Zebrafish regenerating", "#2a9d55"),
        ("mouse_regenerating", "Mouse regenerating", "#2f6fbf"),
        ("mouse_scarring", "Mouse scarring", "#c8632b")]
TISSUE_MARKERS = {"heart": "o", "fin": "^", "digit_tip": "^", "skin": "s"}


# ---------------- inputs (the same as scCODA.fit_pooled) ----------------
def pooled_inputs(accessions=preprocess_data.ACCESSIONS):
    design = scCODA.read_all_designs(accessions)
    counts = scCODA.count_all_cells(accessions, design)
    covariates = scCODA.keep_usable(scCODA.condition_covariates(design))
    reference = scCODA.choose_references(counts)[0]          # the most stable cell type, as in the main fit
    return counts, covariates, reference


# ---------------- the two fits ----------------
def fit_spike_and_slab(counts, covariates, reference):
    """scCODA as in scCODA.fit_sccoda, but returns every draw of the effects: array (draws, covariates, cell types)."""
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
    parameters = data["coda"].uns["scCODA_params"]
    draws = np.array(parameters["mcmc"]["samples"]["beta"])
    return draws, list(parameters["covariate_names"]), float(np.mean(parameters["mcmc"]["acceptance_rate"]))


def normal_prior_model(counts, covariates, reference_index):
    """Dirichlet-multinomial model like scCODA's, with a plain Normal prior on every effect."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as distributions

    number_of_covariates, number_of_cell_types = covariates.shape[1], counts.shape[1]
    intercept = numpyro.sample("intercept", distributions.Normal(0.0, 5.0).expand([number_of_cell_types]))
    effects = numpyro.sample("effects", distributions.Normal(0.0, NORMAL_PRIOR_SD)
                             .expand([number_of_covariates, number_of_cell_types - 1]))
    zeros = jnp.zeros((number_of_covariates, 1))
    beta = jnp.concatenate([effects[:, :reference_index], zeros, effects[:, reference_index:]], axis=1)
    numpyro.deterministic("beta", beta)
    concentrations = jnp.exp(intercept + covariates @ beta)
    numpyro.sample("counts", distributions.DirichletMultinomial(concentrations, total_count=counts.sum(axis=1),
                                                              validate_args=False),   # counts carry the 0.5 pseudocount, so are not integers
                   obs=counts)


def fit_normal_prior(counts, covariates, reference):
    import jax
    from numpyro.infer import MCMC, NUTS

    count_array = counts.to_numpy(dtype=float).copy()
    count_array[count_array == 0] = 0.5                   # the same pseudocount scCODA adds
    reference_index = list(counts.columns).index(reference)
    sampler = MCMC(NUTS(normal_prior_model), num_warmup=scCODA.NUM_WARMUP, num_samples=scCODA.NUM_SAMPLES,
                   progress_bar=False)
    sampler.run(jax.random.PRNGKey(scCODA.SEED), count_array, covariates.to_numpy(dtype=float), reference_index,
                extra_fields=("accept_prob",))
    draws = np.array(sampler.get_samples()["beta"])
    acceptance_rate = float(np.mean(sampler.get_extra_fields()["accept_prob"]))
    return draws, list(covariates.columns), acceptance_rate


# ---------------- summaries ----------------
def highest_density_interval(values, probability=INTERVAL):
    """Narrowest interval that holds the given share of the draws."""
    values = np.sort(values)
    width = int(np.ceil(probability * len(values)))
    starts = values[: len(values) - width + 1]
    ends = values[width - 1:]
    best = np.argmin(ends - starts)
    return starts[best], ends[best]


def summarize(draws, covariate_names, cell_types, reference, prior, acceptance_rate):
    rows = []
    for covariate_index, covariate in enumerate(covariate_names):
        for cell_type_index, cell_type in enumerate(cell_types):
            values = draws[:, covariate_index, cell_type_index] / np.log(2)      # natural log -> log2
            lower, upper = highest_density_interval(values)
            rows.append(dict(prior=prior, comparison=covariate, cell_type=cell_type, reference=reference,
                             posterior_mean=values.mean(), posterior_median=np.median(values),
                             lower_89=lower, upper_89=upper,
                             interval_excludes_zero=bool(lower > 0 or upper < 0) and cell_type != reference,
                             probability_above_zero=np.mean(values > 0),
                             inclusion_probability=np.mean(np.abs(values) > 1e-3 / np.log(2)),
                             acceptance_rate=acceptance_rate))
    return pd.DataFrame(rows)


# ---------------- run ----------------
def run(accessions=preprocess_data.ACCESSIONS, priors=PRIORS, rerun=False, reference=None):
    """Fits each prior once and saves the draws; later calls reload them unless the counts or settings changed.

    reference: a cell type name to use instead of the automatic choice; its results go in a subfolder
    full_posterior/reference_<name>/ so the main fit is kept.
    """
    counts, covariates, automatic_reference = pooled_inputs(accessions)
    folder = OUTPUT_FOLDER if reference is None else OUTPUT_FOLDER / f"reference_{reference}"
    reference = reference or automatic_reference
    if reference not in counts.columns:
        raise ValueError(f"{reference} is not one of the pooled cell types: {list(counts.columns)}")
    folder.mkdir(parents=True, exist_ok=True)
    settings = scCODA.current_settings() | dict(accessions=list(accessions), reference=reference,
                                                normal_prior_sd=NORMAL_PRIOR_SD, covariates=list(covariates.columns))
    counts_file = folder / "cell_counts.csv"
    same_counts = counts_file.exists() and pd.read_csv(counts_file, index_col=0).equals(
        counts.rename_axis(None).rename_axis(None, axis=1))
    print(f"pooled: {len(counts)} samples, reference cell type {reference}")

    tables = {}
    for prior in priors:
        draws_file = folder / f"draws_{prior}.npz"
        settings_file = folder / f"settings_{prior}.json"
        unchanged = (not rerun and same_counts and draws_file.exists() and settings_file.exists()
                     and json.loads(settings_file.read_text()) == settings)
        if unchanged:
            print(f"  {prior}: using saved draws")
            saved = np.load(draws_file, allow_pickle=False)
            draws, covariate_names = saved["beta"], list(saved["covariate_names"])
            acceptance_rate = float(saved["acceptance_rate"])
        else:
            print(f"  {prior}: fitting ({scCODA.NUM_SAMPLES} draws) ...")
            fit = fit_spike_and_slab if prior == "spike_and_slab" else fit_normal_prior
            draws, covariate_names, acceptance_rate = fit(counts, covariates, reference)
            np.savez_compressed(draws_file, beta=draws, covariate_names=np.array(covariate_names),
                                cell_types=np.array(list(counts.columns)), acceptance_rate=acceptance_rate)
            settings_file.write_text(json.dumps(settings, indent=1))
        table = summarize(draws, covariate_names, list(counts.columns), reference, prior, acceptance_rate)
        table.to_csv(folder / f"full_posterior_{prior}.csv", index=False)
        tables[prior] = table
        print(f"  {prior}: acceptance rate {acceptance_rate:.2f}, "
              f"{int(table['interval_excludes_zero'].sum())} changes with an 89% HDI that leaves out 0")
    counts.rename_axis(None).rename_axis(None, axis=1).to_csv(counts_file)
    return tables


# ---------------- figure ----------------
def plot(table, prior, study_vs_pooled=None, file_name=None, order="alphabetical", label=""):
    """Pooled three-panel figure in the report style; dots are posterior means with the 89% HDI of all draws.

    Cell types whose HDI leaves out 0 in at least one arm are listed first, above a dashed line, and the rest
    follow in alphabetical order. Filled dot = HDI leaves out 0, open dot = HDI includes 0. Faded shapes are the
    single-study scCODA changes (heart, fin / digit tip, skin).
    order (for the top block, and for the whole list if nothing passes): "alphabetical"; "increase" (largest
    average posterior mean over the three arms first); or "change" (largest change in either direction, in any
    arm, first).
    """
    if study_vs_pooled is None:
        study_vs_pooled = pd.read_csv(preprocess_data.RESULTS_FOLDER / "cell_type_growth" / "pooled" / "study_vs_pooled.csv")
    table = table[table["cell_type"] != "other"]
    reference = table["reference"].iloc[0]
    arm_names = [comparison for comparison, _, _ in ARMS]
    arm_rows = table[table["comparison"].isin(arm_names)]
    arm_means = arm_rows.pivot_table(index="cell_type", columns="comparison", values="posterior_mean")
    if order == "increase":
        ranked = list(arm_means.mean(axis=1).sort_values(ascending=False).index)
    elif order == "change":
        ranked = list(arm_means.abs().max(axis=1).sort_values(ascending=False).index)
    else:
        ranked = sorted(arm_means.index)
    passing = set(arm_rows.loc[arm_rows["interval_excludes_zero"].astype(bool), "cell_type"])
    top_block = [cell_type for cell_type in ranked if cell_type in passing]
    cell_types = top_block + sorted(cell_type for cell_type in ranked if cell_type not in passing)
    row_of = {name: row for row, name in enumerate(cell_types)}

    study_rows = study_vs_pooled[study_vs_pooled["comparison"].isin(arm_names)]
    largest = max(arm_rows[["lower_89", "upper_89"]].abs().max().max(), study_rows["sccoda_log2_change_study"].abs().max())
    limit = max(3.6, float(np.ceil(largest * 2) / 2) + 0.2)

    figure, axes = plt.subplots(1, 3, figsize=(11, 5.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, (comparison, title, color) in zip(axes, ARMS):
        arm = arm_rows[arm_rows["comparison"] == comparison]
        axis.axvline(0, color="#999999", linewidth=1)
        for _, row in arm.iterrows():
            if row["cell_type"] == reference:
                continue
            y = row_of[row["cell_type"]]
            mean = row["posterior_mean"]
            axis.errorbar(mean, y, xerr=[[mean - row["lower_89"]], [row["upper_89"] - mean]], fmt="o", color=color,
                          markersize=6, elinewidth=1, capsize=3, capthick=1, zorder=3,
                          markerfacecolor=color if row["interval_excludes_zero"] else "white")
        studies = study_rows[(study_rows["comparison"] == comparison) & (study_rows["sccoda_log2_change_study"] != 0)
                             & study_rows["cell_type"].isin(cell_types)]
        for _, row in studies.iterrows():
            axis.scatter(row["sccoda_log2_change_study"], row_of[row["cell_type"]] + 0.28,
                         marker=TISSUE_MARKERS[row["tissue"]], s=22, color=color, alpha=0.45, linewidths=0, zorder=2)
        if top_block and len(top_block) < len(cell_types):
            axis.axhline(len(top_block) - 0.5, color="#bbbbbb", linewidth=1, linestyle="--")
        axis.set_title(title, fontsize=10, fontweight="bold", color=color)
        axis.set_xlim(-limit, limit)
        axis.grid(axis="x", color="#eeeeee")
        axis.set_axisbelow(True)
        axis.set_xlabel("scCODA log2 change\n(injured vs uninjured)", fontsize=9)
    labels = [name.replace("_", " ") + (" (reference)" if name == reference else "") for name in cell_types]
    axes[0].set_yticks(range(len(cell_types)), labels, fontsize=9)
    axes[0].invert_yaxis()

    legend_handles = [
        plt.Line2D([], [], marker="o", color="#555555", linewidth=2, label="pooled estimate with 89% interval"),
        plt.Line2D([], [], marker="o", color="#555555", markerfacecolor="white", linewidth=2,
                   label="interval includes 0"),
        plt.Line2D([], [], marker="o", linestyle="", color="#999999", alpha=0.6, label="single study: heart"),
        plt.Line2D([], [], marker="^", linestyle="", color="#999999", alpha=0.6, label="single study: fin / digit tip"),
        plt.Line2D([], [], marker="s", linestyle="", color="#999999", alpha=0.6, label="single study: skin"),
    ]
    figure.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False,
                  fontsize=8.5)
    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
    if file_name is None:
        ending = "" if order == "alphabetical" else f"_sorted_by_{order}"
        file_name = f"sccoda_pooled_three_tissues_full_posterior_{prior}{label}{ending}.png"
    figure.savefig(FIGURE_FOLDER / file_name, dpi=200, bbox_inches="tight")
    return figure
