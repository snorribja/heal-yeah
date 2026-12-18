import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import preprocess_data
import scCODA

OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "cell_type_growth" / "pooled" / "full_posterior"
FIGURE_FOLDER = preprocess_data.RESULTS_FOLDER / "report_figures"
INTERVAL = 0.89
NORMAL_PRIOR_SD = 1.0
PRIORS = ["spike_and_slab", "normal"]

ARMS = [("zebrafish_regenerating", "Zebrafish regenerating", "#2a9d55"),
        ("mouse_regenerating", "Mouse regenerating", "#2f6fbf"),
        ("mouse_scarring", "Mouse scarring", "#c8632b")]
TISSUE_MARKERS = {"heart": "o", "fin": "^", "digit_tip": "^", "skin": "s"}


def pooled_inputs(accessions=preprocess_data.ACCESSIONS):
    design = scCODA.read_all_designs(accessions)
    counts = scCODA.count_all_cells(accessions, design)
    covariates = scCODA.keep_usable(scCODA.condition_covariates(design))
    reference = scCODA.choose_references(counts)[0]
    return counts, covariates, reference


def fit_spike_and_slab(counts, covariates, reference):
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
                                                              validate_args=False),
                   obs=counts)


def fit_normal_prior(counts, covariates, reference):
    import jax
    from numpyro.infer import MCMC, NUTS

    count_array = counts.to_numpy(dtype=float).copy()
    count_array[count_array == 0] = 0.5
    reference_index = list(counts.columns).index(reference)
    sampler = MCMC(NUTS(normal_prior_model), num_warmup=scCODA.NUM_WARMUP, num_samples=scCODA.NUM_SAMPLES,
                   progress_bar=False)
    sampler.run(jax.random.PRNGKey(scCODA.SEED), count_array, covariates.to_numpy(dtype=float), reference_index,
                extra_fields=("accept_prob",))
    draws = np.array(sampler.get_samples()["beta"])
    acceptance_rate = float(np.mean(sampler.get_extra_fields()["accept_prob"]))
    return draws, list(covariates.columns), acceptance_rate


def highest_density_interval(values, probability=INTERVAL):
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
            values = draws[:, covariate_index, cell_type_index] / np.log(2)
            lower, upper = highest_density_interval(values)
            rows.append(dict(prior=prior, comparison=covariate, cell_type=cell_type, reference=reference,
                             posterior_mean=values.mean(), posterior_median=np.median(values),
                             lower_89=lower, upper_89=upper,
                             interval_excludes_zero=bool(lower > 0 or upper < 0) and cell_type != reference,
                             probability_above_zero=np.mean(values > 0),
                             inclusion_probability=np.mean(np.abs(values) > 1e-3 / np.log(2)),
                             acceptance_rate=acceptance_rate))
    return pd.DataFrame(rows)


def run(accessions=preprocess_data.ACCESSIONS, priors=PRIORS, rerun=False, reference=None):
    counts, covariates, automatic_reference = pooled_inputs(accessions)
    reference = reference or automatic_reference
    folder = OUTPUT_FOLDER if reference == automatic_reference else OUTPUT_FOLDER / f"reference_{reference}"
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


def plot(table, study_vs_pooled=None, file_name="sccoda_pooled.png"):
    if study_vs_pooled is None:
        study_vs_pooled = pd.read_csv(preprocess_data.RESULTS_FOLDER / "cell_type_growth" / "pooled" / "study_vs_pooled.csv")
    table = table[table["cell_type"] != "other"]
    reference = table["reference"].iloc[0]
    arm_names = [comparison for comparison, _, _ in ARMS]
    arm_rows = table[table["comparison"].isin(arm_names)]
    arm_means = arm_rows.pivot_table(index="cell_type", columns="comparison", values="posterior_mean")
    ranked = list(arm_means.abs().max(axis=1).sort_values(ascending=False).index)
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
                          markersize=6, elinewidth=1, capsize=3, capthick=1, zorder=3)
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

    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_FOLDER / file_name, dpi=200, bbox_inches="tight")
    return figure


REFERENCES = ["fibroblast", "endothelial", "mural"]
REFERENCE_MARKERS = {"fibroblast": "o", "endothelial": "^", "mural": "s"}
SEVERAL_REFERENCES_FOLDER = OUTPUT_FOLDER / "several_references"


def load_draws(reference, prior="normal"):
    folder = OUTPUT_FOLDER if reference == REFERENCES[0] else OUTPUT_FOLDER / f"reference_{reference}"
    saved = np.load(folder / f"draws_{prior}.npz", allow_pickle=False)
    return saved["beta"] / np.log(2), list(saved["covariate_names"]), list(saved["cell_types"])


def run_several_references(references=REFERENCES, prior="normal", rerun=False):
    for reference in references:
        run(priors=[prior], reference=reference, rerun=rerun)

    run_rows, pooled_rows = [], []
    all_draws = {reference: load_draws(reference, prior) for reference in references}
    covariate_names, cell_types = all_draws[references[0]][1], all_draws[references[0]][2]
    for comparison in scCODA.CONDITIONS:
        for cell_type in cell_types:
            pooled_draws = []
            for reference in references:
                if reference == cell_type:
                    continue
                draws, names, types = all_draws[reference]
                values = draws[:, names.index(comparison), types.index(cell_type)]
                pooled_draws.append(values)
                run_rows.append(dict(comparison=comparison, cell_type=cell_type, reference=reference,
                                     posterior_mean=values.mean()))
            pooled_draws = np.concatenate(pooled_draws)
            lower, upper = highest_density_interval(pooled_draws)
            pooled_rows.append(dict(comparison=comparison, cell_type=cell_type,
                                    mean_log2_change=pooled_draws.mean(), lower_89=lower, upper_89=upper,
                                    interval_excludes_zero=bool(lower > 0 or upper < 0),
                                    probability_above_zero=np.mean(pooled_draws > 0),
                                    runs_used=len(references) - int(cell_type in references)))
    pooled, runs = pd.DataFrame(pooled_rows), pd.DataFrame(run_rows)
    SEVERAL_REFERENCES_FOLDER.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(SEVERAL_REFERENCES_FOLDER / f"pooled_{prior}.csv", index=False)
    runs.to_csv(SEVERAL_REFERENCES_FOLDER / f"per_reference_{prior}.csv", index=False)
    return pooled, runs


def plot_several_references(pooled, runs, file_name="sccoda_pooled_several_references.png"):
    pooled = pooled[pooled["cell_type"] != "other"]
    runs = runs[runs["cell_type"] != "other"]
    references = list(runs["reference"].unique())
    arm_means = pooled.pivot_table(index="cell_type", columns="comparison", values="mean_log2_change")
    ranked = list(arm_means.abs().max(axis=1).sort_values(ascending=False).index)
    passing = set(pooled.loc[pooled["interval_excludes_zero"].astype(bool), "cell_type"])
    top_block = [cell_type for cell_type in ranked if cell_type in passing]
    cell_types = top_block + sorted(cell_type for cell_type in ranked if cell_type not in passing)
    row_of = {name: row for row, name in enumerate(cell_types)}

    largest = max(pooled[["lower_89", "upper_89"]].abs().max().max(), runs["posterior_mean"].abs().max())
    limit = max(3.6, float(np.ceil(largest * 2) / 2) + 0.2)

    figure, axes = plt.subplots(1, 3, figsize=(11, 5.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, (comparison, title, color) in zip(axes, ARMS):
        arm = pooled[pooled["comparison"] == comparison]
        axis.axvline(0, color="#999999", linewidth=1)
        for _, row in arm.iterrows():
            y = row_of[row["cell_type"]]
            mean = row["mean_log2_change"]
            axis.errorbar(mean, y, xerr=[[mean - row["lower_89"]], [row["upper_89"] - mean]], fmt="o", color=color,
                          markersize=6, elinewidth=1, capsize=3, capthick=1, zorder=3)
        for _, row in runs[runs["comparison"] == comparison].iterrows():
            axis.scatter(row["posterior_mean"], row_of[row["cell_type"]] + 0.28,
                         marker=REFERENCE_MARKERS.get(row["reference"], "D"), s=22, color=color, alpha=0.45,
                         linewidths=0, zorder=2)
        axis.set_title(title, fontsize=10, fontweight="bold", color=color)
        axis.set_xlim(-limit, limit)
        axis.grid(axis="x", color="#eeeeee")
        axis.set_axisbelow(True)
        axis.set_xlabel("scCODA log2 change\n(injured vs uninjured)", fontsize=9)
    axes[0].set_yticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types], fontsize=9)
    axes[0].invert_yaxis()
    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_FOLDER / file_name, dpi=200, bbox_inches="tight")
    return figure
