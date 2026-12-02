"""Step 3: which cell types grow.

For each study, counts the cells of each type in each sample, then tests with scCODA whether a
cell type makes up more or less of the tissue after injury than in the uninjured samples.

scCODA only sees these counts (samples x cell types), not genes. Its changes are relative to a
reference cell type that is assumed not to change, so every study is fit twice, with the two
most stable cell types as references. A change is "confident" only if scCODA calls it in both
fits with the same direction and its 89% interval (covering both fits) leaves out 0. Each fit's
sampler acceptance rate is saved too (acceptance_ok is False when it is outside 0.6-0.95).

The simpler check is the raw change: log2 of the average share of a cell type in the injured
samples divided by its average share in the uninjured samples.

Reads the cell types from outputs/cell_types/<GSE>.csv (one row per cell, columns sample and
cell_type) and the sample design from data/preprocessed/design.csv. Writes outputs/cell_type_growth/:

    cell_counts.csv       cells per sample and cell type
    raw_change.csv        the simpler check
    sccoda_effects.csv    every scCODA result (each study and reference cell type)
    growth_table.csv      one row per study, comparison and cell type, with both answers side by side
    per_study/            the same per study, plus the settings used

Pooled over all studies (run_pooled), one fit with every sample of every study. Each study (and each
uninjured group, e.g. P1 and P8 hearts) keeps its own starting mix of cell types, and the injury
changes are shared by condition: zebrafish regenerating, mouse regenerating and mouse scarring
(no zebrafish study has a scarring condition). A second fit gives the differences between
conditions directly: mouse scarring minus mouse regenerating, and zebrafish minus mouse
regenerating. The same difference is also fit within each study that has both conditions.
Writes to outputs/cell_type_growth/pooled/:

    pooled_conditions.csv     pooled change per condition and cell type, with 89% intervals
    pooled_differences.csv    pooled differences between conditions
    study_differences.csv     scarring minus regenerating within each study that has both
    study_vs_pooled.csv       every study's change (and difference) next to the pooled one

Results are saved together with the settings and the cell counts used; running again only
reloads them unless one of these changed (rerun=True forces a new fit).

plot_heatmaps(growth_table) draws the per-study results as two heatmaps side by side (raw change and
scCODA change, with a star where scCODA is confident), with the studies grouped by condition. It is
saved to outputs/cell_type_growth/figures/. plot_presence(growth_table, pooled["conditions"]) draws one dot per
study and cell type (large and coloured where scCODA is confident) next to the pooled change per condition.

Usage:
    import scCODA
    growth_table = scCODA.run()
    pooled = scCODA.run_pooled()
    scCODA.plot_heatmaps(growth_table)
    scCODA.plot_presence(growth_table, pooled["conditions"])
"""
import json

import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt

import preprocess_data

# ---------------- settings ----------------
FDR = 0.1                      # false discovery rate for scCODA's calls
NUM_SAMPLES = 10000            # MCMC samples per fit
NUM_WARMUP = 1000
MIN_CELLS_PER_TYPE = 20        # a cell type with fewer cells in a study is added to "other"
LEFT_OUT_TYPES = ["unassigned"]   # always added to "other"
SPLIT_BY_PHASE = False         # True: one comparison per injury phase (early, mid, late) instead of all together
PSEUDOCOUNT = 0.5              # cells added to every cell type in every sample for the raw change
SEED = 0
INTERVAL_MUST_EXCLUDE_ZERO = True   # a change only counts as confident when its 89% interval leaves out 0
LOW_ACCEPTANCE, HIGH_ACCEPTANCE = 0.6, 0.95   # pertpy warns outside this range: the sampler may not have worked well

CELL_TYPE_FOLDER = preprocess_data.RESULTS_FOLDER / "cell_types"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "cell_type_growth"


# ---------------- inputs ----------------
def read_design(accession):
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv")
    design = design[(design["accession"] == accession) & (design["role"] != "exclude")]
    return design.set_index("sample")


def count_cells(accession, design):
    """Cells per sample (rows) and cell type (columns). Rare and unassigned types go into "other"."""
    cells = pd.read_csv(CELL_TYPE_FOLDER / f"{accession}.csv", usecols=["sample", "cell_type"])
    cells = cells[cells["sample"].isin(design.index)]
    counts = pd.crosstab(cells["sample"], cells["cell_type"]).reindex(design.index, fill_value=0)

    total_per_type = counts.sum()
    rare = [cell_type for cell_type in counts.columns
            if total_per_type[cell_type] < MIN_CELLS_PER_TYPE or cell_type in LEFT_OUT_TYPES or cell_type == "other"]
    kept = counts.drop(columns=rare)
    if rare:
        kept["other"] = counts[rare].sum(axis=1)
    return kept


def comparison_name(row):
    """The injured group a sample belongs to, e.g. "regenerating" or "scarring_early"."""
    if row["role"] != "injured":
        return ""
    return row["outcome"] + "_" + row["phase"] if SPLIT_BY_PHASE else row["outcome"]


def make_covariates(design):
    """One 0/1 column per injured comparison, plus columns for a second uninjured group and for digestion time."""
    comparisons = design.apply(comparison_name, axis=1)
    covariates = pd.DataFrame(index=design.index)
    for comparison in sorted(set(comparisons) - {""}):
        covariates[comparison] = (comparisons == comparison).astype(float)
    # GSE153480: P1 and P8 hearts each have their own uninjured samples
    for group in sorted(design["group"].unique())[1:]:
        covariates["group_" + group] = (design["group"] == group).astype(float)
    # GSE135985: samples digested for 4 h instead of 1 h
    if design["digestion_hours"].nunique() > 1:
        covariates["digested_4_hours"] = (design["digestion_hours"] == 4).astype(float)
    return covariates


def choose_references(counts):
    """The two cell types whose share changes least between samples (preferring types found in every sample)."""
    shares = counts.div(counts.sum(axis=1), axis=0)
    candidates = [cell_type for cell_type in counts.columns if cell_type != "other"]
    samples_without = (counts[candidates] == 0).sum()
    variation = shares[candidates].std() / shares[candidates].mean()
    return sorted(candidates, key=lambda cell_type: (samples_without[cell_type], variation[cell_type]))[:2]


# ---------------- the simpler check ----------------
def raw_change(accession, counts, design, covariates):
    shares = (counts + PSEUDOCOUNT).div((counts + PSEUDOCOUNT).sum(axis=1), axis=0)
    comparisons = [column for column in covariates.columns
                   if not column.startswith(("group_", "digested_"))]
    rows = []
    for comparison in comparisons:
        injured = covariates.index[covariates[comparison] == 1]
        groups = design.loc[injured, "group"].unique()
        uninjured = design.index[(design["role"] == "baseline") & design["group"].isin(groups)]
        for cell_type in counts.columns:
            if cell_type == "other":
                continue
            share_injured, share_uninjured = shares.loc[injured, cell_type].mean(), shares.loc[uninjured, cell_type].mean()
            rows.append(dict(accession=accession, comparison=comparison, cell_type=cell_type,
                             n_uninjured_samples=len(uninjured), n_injured_samples=len(injured),
                             percent_uninjured=100 * share_uninjured, percent_injured=100 * share_injured,
                             raw_log2_change=np.log2(share_injured / share_uninjured)))
    return pd.DataFrame(rows)


# ---------------- scCODA ----------------
def fit_sccoda(counts, covariates, reference):
    """One scCODA fit. Returns one row per covariate and cell type."""
    import pertpy

    adata = ad.AnnData(X=counts.to_numpy(dtype=np.float32), obs=covariates.copy(),
                       var=pd.DataFrame(index=counts.columns.astype(str)))
    adata.obs.index = adata.obs.index.astype(str)
    adata.obs.index.name = None               # pertpy fails if the index has a name
    model = pertpy.tl.Sccoda()
    data = model.load(adata, type="sample_level")
    data = model.prepare(data, modality_key="coda", formula=" + ".join(covariates.columns),
                         reference_cell_type=reference)
    model.run_nuts(data, modality_key="coda", num_samples=NUM_SAMPLES, num_warmup=NUM_WARMUP, rng_key=SEED)
    model.set_fdr(data, modality_key="coda", est_fdr=FDR)
    acceptance_rate = float(data["coda"].uns["scCODA_params"]["mcmc"]["acceptance_rate"])

    rows = []
    for key in data["coda"].varm.keys():
        if not key.startswith("effect_df_"):
            continue
        effects = data["coda"].varm[key]
        # newer pertpy reports an 89% equal-tailed interval; older pertpy (the only one for Python 3.9) a 94% HDI
        if "ETI 89% lower" in effects.columns:
            lower_column, upper_column = "ETI 89% lower", "ETI 89% upper"
        else:
            lower_column, upper_column = "HDI 3%", "HDI 97%"
        for cell_type, effect in effects.iterrows():
            rows.append(dict(covariate=key[len("effect_df_"):], cell_type=cell_type,
                             sccoda_log2_change=effect["Final Parameter"] / np.log(2),
                             lower_89=effect[lower_column] / np.log(2), upper_89=effect[upper_column] / np.log(2),
                             inclusion_probability=effect["Inclusion probability"],
                             credible=bool(effect["Final Parameter"] != 0), acceptance_rate=acceptance_rate))
    return pd.DataFrame(rows)


def keep_usable(covariates):
    """Drop covariates that never change, or that repeat an earlier column (scCODA cannot fit those)."""
    kept = []
    for column in covariates.columns:
        values = covariates[column].values
        if covariates[column].nunique() > 1 and not any(np.array_equal(values, covariates[k].values) for k in kept):
            kept.append(column)
    return covariates[kept]


def combine(accession, raw, effects, references):
    """Side-by-side table: raw change, scCODA change with each reference, and the confident call."""
    table = raw.copy()
    for number, reference in enumerate(references, start=1):
        fit = effects[effects["reference"] == reference].rename(columns={"covariate": "comparison"})
        columns = ["sccoda_log2_change", "lower_89", "upper_89", "credible"]
        acceptance_rate = fit["acceptance_rate"].iloc[0]
        fit = fit[["comparison", "cell_type"] + columns].copy()
        fit["credible"] = fit["credible"].astype(float)          # 1 or 0, so the reference row can be left empty
        fit.loc[fit["cell_type"] == reference, columns] = np.nan
        table = table.merge(fit.rename(columns={column: f"{column}_{number}" for column in columns}),
                            on=["comparison", "cell_type"], how="left")
        table[f"reference_{number}"] = reference
        table[f"acceptance_rate_{number}"] = acceptance_rate

    changes = table[["sccoda_log2_change_1", "sccoda_log2_change_2"]].to_numpy(dtype=float)
    credible = table[["credible_1", "credible_2"]].to_numpy(dtype=float)
    fitted = ~np.isnan(changes)                     # False where the type was the reference
    # confident: credible in every fit where the type is not the reference, with the same sign
    called_in_every_fit = np.where(fitted, credible == 1, True).all(axis=1)
    same_sign = np.array([len(set(np.sign(row[~np.isnan(row)]))) == 1 for row in changes])
    table["credible_in_both_fits"] = called_in_every_fit & fitted.any(axis=1) & same_sign
    mean_change = np.nanmean(changes, axis=1)
    table["sccoda_log2_change"] = mean_change
    # an interval that covers both fits
    table["lower_89"] = table[["lower_89_1", "lower_89_2"]].min(axis=1)
    table["upper_89"] = table[["upper_89_1", "upper_89_2"]].max(axis=1)
    table["interval_excludes_zero"] = (table["lower_89"] > 0) | (table["upper_89"] < 0)
    table["confident"] = table["credible_in_both_fits"]
    if INTERVAL_MUST_EXCLUDE_ZERO:
        table["confident"] = table["confident"] & table["interval_excludes_zero"]
    rates = table[["acceptance_rate_1", "acceptance_rate_2"]]
    table["acceptance_ok"] = ((rates >= LOW_ACCEPTANCE) & (rates <= HIGH_ACCEPTANCE)).all(axis=1)
    table["direction"] = np.where(~table["confident"], "", np.where(mean_change > 0, "grows", "shrinks"))
    table["agrees_with_raw"] = np.where(~table["confident"], "",
                                        np.where(np.sign(mean_change) == np.sign(table["raw_log2_change"]), "yes", "no"))
    return table


# ---------------- one study ----------------
def current_settings():
    return dict(code_version=4, interval_must_exclude_zero=INTERVAL_MUST_EXCLUDE_ZERO, fdr=FDR, num_samples=NUM_SAMPLES, num_warmup=NUM_WARMUP,
                min_cells_per_type=MIN_CELLS_PER_TYPE, left_out_types=LEFT_OUT_TYPES,
                split_by_phase=SPLIT_BY_PHASE, pseudocount=PSEUDOCOUNT, seed=SEED)


def run_study(accession, rerun=False):
    folder = OUTPUT_FOLDER / "per_study"
    folder.mkdir(parents=True, exist_ok=True)
    design = read_design(accession)
    counts = count_cells(accession, design)
    saved = {name: folder / f"{accession}_{name}.csv" for name in ["cell_counts", "raw_change", "effects", "growth"]}
    settings_file = folder / f"{accession}_settings.json"

    if not rerun and settings_file.exists() and all(file.exists() for file in saved.values()):
        same_settings = json.loads(settings_file.read_text()) == current_settings()
        same_counts = pd.read_csv(saved["cell_counts"], index_col=0).equals(counts.rename_axis(None).rename_axis(None, axis=1))
        if same_settings and same_counts:
            print(f"{accession}: settings and cell counts unchanged, using saved results")
            return {name: pd.read_csv(file) for name, file in saved.items() if name != "cell_counts"} | {"cell_counts": counts}

    covariates = keep_usable(make_covariates(design))
    references = choose_references(counts)
    print(f"{accession}: {len(counts)} samples, cell types {list(counts.columns)}")
    print(f"  comparisons and other covariates: {list(covariates.columns)}; references: {references}")
    raw = raw_change(accession, counts, design, covariates)

    effects = []
    for reference in references:
        print(f"  fitting scCODA with reference {reference} ...")
        effects.append(fit_sccoda(counts, covariates, reference).assign(reference=reference))
    effects = pd.concat(effects, ignore_index=True).assign(accession=accession)
    growth = combine(accession, raw, effects, references)

    counts.rename_axis(None).rename_axis(None, axis=1).to_csv(saved["cell_counts"])
    raw.to_csv(saved["raw_change"], index=False)
    effects.to_csv(saved["effects"], index=False)
    growth.to_csv(saved["growth"], index=False)
    settings_file.write_text(json.dumps(current_settings(), indent=1))
    return dict(cell_counts=counts, raw_change=raw, effects=effects, growth=growth)


# ---------------- all studies ----------------
def run(accessions=preprocess_data.ACCESSIONS, rerun=False):
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    results = {accession: run_study(accession, rerun=rerun) for accession in accessions}

    cell_counts = pd.concat({accession: result["cell_counts"] for accession, result in results.items()},
                            names=["accession", "sample"]).fillna(0).astype(int)
    cell_counts.to_csv(OUTPUT_FOLDER / "cell_counts.csv")
    pd.concat([result["raw_change"] for result in results.values()]).to_csv(OUTPUT_FOLDER / "raw_change.csv", index=False)
    pd.concat([result["effects"] for result in results.values()]).to_csv(OUTPUT_FOLDER / "sccoda_effects.csv", index=False)
    growth_table = pd.concat([result["growth"] for result in results.values()], ignore_index=True)
    growth_table.to_csv(OUTPUT_FOLDER / "growth_table.csv", index=False)

    confident = growth_table[growth_table["confident"]]
    print(f"\n{len(confident)} confident changes out of {len(growth_table)} (study, comparison, cell type):")
    print(confident[["accession", "comparison", "cell_type", "direction", "raw_log2_change",
                     "sccoda_log2_change_1", "sccoda_log2_change_2", "agrees_with_raw"]].to_string(index=False))
    print("Saved to", OUTPUT_FOLDER)
    return growth_table


def load():
    return pd.read_csv(OUTPUT_FOLDER / "growth_table.csv")


# ---------------- pooled over all studies ----------------
CONDITIONS = ["zebrafish_regenerating", "mouse_regenerating", "mouse_scarring"]
DIFFERENCES = {"scarring_minus_regenerating": ("mouse_scarring", "mouse_regenerating"),
               "zebrafish_minus_mouse_regenerating": ("zebrafish_regenerating", "mouse_regenerating")}


def read_all_designs(accessions):
    return pd.concat([read_design(accession).assign(accession=accession) for accession in accessions])


def count_all_cells(accessions, design):
    """Cells per sample and cell type for all studies together. A type with too few cells in all studies goes into "other"."""
    counts = []
    for accession in accessions:
        cells = pd.read_csv(CELL_TYPE_FOLDER / f"{accession}.csv", usecols=["sample", "cell_type"])
        counts.append(pd.crosstab(cells["sample"], cells["cell_type"]))
    counts = pd.concat(counts).fillna(0).astype(int).reindex(design.index, fill_value=0)
    total_per_type = counts.sum()
    rare = [cell_type for cell_type in counts.columns
            if total_per_type[cell_type] < MIN_CELLS_PER_TYPE or cell_type in LEFT_OUT_TYPES
            or cell_type == "other" or "_only_" in cell_type]          # species-only clusters differ between studies
    kept = counts.drop(columns=rare)
    if rare:
        kept["other"] = counts[rare].sum(axis=1)
    return kept


def group_columns(design):
    """One 0/1 column per uninjured group after the first, so every study (and P1 and P8 hearts) has its own starting mix."""
    columns = pd.DataFrame(index=design.index)
    for group in sorted(design["group"].unique())[1:]:
        columns["group_" + group] = (design["group"] == group).astype(float)
    return columns


def condition_covariates(design):
    """One 0/1 column per condition (species and outcome) for the injured samples."""
    injured = design["role"] == "injured"
    condition = design["species"] + "_" + design["outcome"].astype(str)
    covariates = pd.DataFrame(index=design.index)
    for name in CONDITIONS:
        covariates[name] = (injured & (condition == name)).astype(float)
    return covariates.join(group_columns(design))


def difference_covariates(design):
    """Same model written so that two of its numbers are the differences between conditions.

    injured = the mouse regenerating change; scarring_minus_regenerating and zebrafish_minus_mouse_regenerating
    are added on top for those samples, so their values are the differences themselves.
    """
    injured = design["role"] == "injured"
    covariates = pd.DataFrame(index=design.index)
    covariates["injured"] = injured.astype(float)
    covariates["scarring_minus_regenerating"] = (injured & (design["outcome"] == "scarring")).astype(float)
    covariates["zebrafish_minus_mouse_regenerating"] = (injured & (design["species"] == "zebrafish")).astype(float)
    return covariates.join(group_columns(design))


def raw_differences(raw, accession):
    """The simpler check for a difference: the raw log2 change of one condition minus that of the other."""
    changes = raw.pivot_table(index="cell_type", columns="comparison", values="raw_log2_change")
    rows = []
    for name, (first, second) in DIFFERENCES.items():
        if first in changes.columns and second in changes.columns:
            rows.append(pd.DataFrame(dict(accession=accession, comparison=name, cell_type=changes.index,
                                          raw_log2_change=(changes[first] - changes[second]).to_numpy())))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fit_both_references(counts, covariates, references, label):
    effects = []
    for reference in references:
        print(f"  {label}: fitting scCODA with reference {reference} ...")
        effects.append(fit_sccoda(counts, covariates, reference).assign(reference=reference))
    return pd.concat(effects, ignore_index=True)


def fit_pooled(accessions):
    design = read_all_designs(accessions)
    counts = count_all_cells(accessions, design)
    references = choose_references(counts)
    print(f"pooled: {len(counts)} samples from {len(accessions)} studies, cell types {list(counts.columns)}")
    print(f"  references: {references}")

    # 1. change per condition
    covariates = keep_usable(condition_covariates(design))
    raw = raw_change("pooled", counts, design, covariates)
    effects = fit_both_references(counts, covariates, references, "conditions")
    conditions = combine("pooled", raw, effects, references)

    # 2. differences between conditions, pooled and within each study that has both
    covariates = keep_usable(difference_covariates(design))
    effects = fit_both_references(counts, covariates, references, "differences")
    differences = combine("pooled", raw_differences(raw, "pooled"), effects, references)

    study_differences = []
    for accession in accessions:
        in_study = design[design["accession"] == accession]
        if set(in_study["outcome"]) >= {"regenerating", "scarring"}:
            study_counts = count_cells(accession, in_study)
            study_covariates = keep_usable(difference_covariates(in_study))
            study_references = choose_references(study_counts)
            study_raw = raw_change(accession, study_counts, in_study,
                                   keep_usable(condition_covariates(in_study)))
            study_effects = fit_both_references(study_counts, study_covariates, study_references, accession)
            study_differences.append(combine(accession, raw_differences(study_raw, accession), study_effects,
                                             study_references))
    study_differences = pd.concat(study_differences, ignore_index=True) if study_differences else pd.DataFrame()
    return dict(cell_counts=counts, conditions=conditions, differences=differences,
                study_differences=study_differences)


def study_vs_pooled(growth_table, design, pooled):
    """Every study's change next to the pooled change for the same condition (and the same for the differences)."""
    keep = ["cell_type", "sccoda_log2_change", "lower_89", "upper_89", "confident", "raw_log2_change"]
    studies = growth_table[growth_table["comparison"].isin(["regenerating", "scarring"])].copy()
    species = design.groupby("accession")["species"].first()
    studies["comparison"] = studies["accession"].map(species) + "_" + studies["comparison"]
    studies = pd.concat([studies, pooled["study_differences"]], ignore_index=True)
    pooled_rows = pd.concat([pooled["conditions"], pooled["differences"]], ignore_index=True)

    table = studies[["accession", "comparison"] + keep].merge(
        pooled_rows[["comparison"] + keep], on=["comparison", "cell_type"], how="left", suffixes=("_study", "_pooled"))
    table["tissue"] = table["accession"].map(design.groupby("accession")["tissue"].first())
    # direction in the study: scCODA's if it is confident there, otherwise the raw change
    study_sign = np.where(table["confident_study"] == True, np.sign(table["sccoda_log2_change_study"]),
                          np.sign(table["raw_log2_change_study"]))
    table["same_direction_as_pooled"] = np.where(table["confident_pooled"] == True,
                                                 np.where(study_sign == np.sign(table["sccoda_log2_change_pooled"]),
                                                          "yes", "no"), "")
    return table[["comparison", "cell_type", "accession", "tissue"]
                 + [column for column in table.columns if column.endswith(("_study", "_pooled")) and column.startswith(tuple(keep))]
                 + ["same_direction_as_pooled"]].sort_values(["comparison", "cell_type", "accession"])


def run_pooled(accessions=preprocess_data.ACCESSIONS, rerun=False):
    """Pooled changes per condition, the differences between conditions, and every study next to the pool."""
    folder = OUTPUT_FOLDER / "pooled"
    folder.mkdir(parents=True, exist_ok=True)
    growth_table = run(accessions, rerun=rerun)          # the per-study fits (reloaded if unchanged)
    design = read_all_designs(accessions)
    counts = count_all_cells(accessions, design)
    names = ["conditions", "differences", "study_differences"]
    settings = current_settings() | dict(accessions=list(accessions))
    settings_file = folder / "pooled_settings.json"
    counts_file = folder / "pooled_cell_counts.csv"

    unchanged = (not rerun and settings_file.exists() and counts_file.exists()
                 and json.loads(settings_file.read_text()) == settings
                 and pd.read_csv(counts_file, index_col=0).equals(counts.rename_axis(None).rename_axis(None, axis=1))
                 and all((folder / f"pooled_{name}.csv").exists() for name in names))
    if unchanged:
        print("pooled: settings and cell counts unchanged, using saved results")
        pooled = {name: pd.read_csv(folder / f"pooled_{name}.csv") for name in names}
    else:
        pooled = fit_pooled(accessions)
        for name in names:
            pooled[name].to_csv(folder / f"pooled_{name}.csv", index=False)
        counts.rename_axis(None).rename_axis(None, axis=1).to_csv(counts_file)
        settings_file.write_text(json.dumps(settings, indent=1))

    comparison = study_vs_pooled(growth_table, design, pooled)
    comparison.to_csv(folder / "study_vs_pooled.csv", index=False)
    pooled["study_vs_pooled"] = comparison

    for name in ["conditions", "differences"]:
        pooled[name] = add_label_check(pooled[name])
        pooled[name].to_csv(folder / f"pooled_{name}.csv", index=False)
        confident = pooled[name][pooled[name]["confident"] == True]
        print(f"\npooled {name}: {len(confident)} confident changes")
        print(confident[["comparison", "cell_type", "direction", "sccoda_log2_change", "lower_89", "upper_89",
                         "raw_log2_change", "labels_match_across_species"]].round(2).to_string(index=False))
        low = pooled[name][~pooled[name]["acceptance_ok"].astype(bool)]["comparison"].unique()
        if len(low):
            print(f"  acceptance rate outside {LOW_ACCEPTANCE}-{HIGH_ACCEPTANCE} for: {list(low)}")

    # zebrafish vs mouse is only meaningful for cell types whose labels match across species
    across = pooled["differences"]
    doubtful = across[(across["comparison"] == "zebrafish_minus_mouse_regenerating") & (across["confident"] == True)
                      & (across["labels_match_across_species"] == False)]
    if len(doubtful):
        print("\nCareful: these zebrafish vs mouse calls use cell types that fail the cross-species label check:",
              list(doubtful["cell_type"]))
    print("Saved to", folder)
    return pooled


def add_label_check(table):
    """Adds labels_match_across_species: does this zebrafish cell type look like the mouse type of the same name?

    Comes from the cross-species check of label_cell_types (empty for types that only one species has).
    """
    check_file = CELL_TYPE_FOLDER / "cross_species_check.csv"
    table = table.drop(columns=["labels_match_across_species"], errors="ignore")
    if not check_file.exists():
        table["labels_match_across_species"] = np.nan
        return table
    passes = pd.read_csv(check_file, index_col=0)["passes"]
    table["labels_match_across_species"] = table["cell_type"].map(passes)
    return table


# ---------------- figures ----------------
# short name of each study's injured arm in the figures: (accession, outcome) -> name
ARM_NAMES = {
    ("GSE145980", "regenerating"): "heart",
    ("GSE137971", "regenerating"): "fin",
    ("GSE306419", "regenerating"): "skin",
    ("GSE153480", "regenerating"): "heart P1",
    ("GSE153480", "scarring"): "heart P8",
    ("GSE143888", "regenerating"): "digit (Johnson)",
    ("GSE135985", "regenerating"): "digit distal",
    ("GSE135985", "scarring"): "digit proximal",
    ("GSE155678", "regenerating"): "skin wound centre",
    ("GSE155678", "scarring"): "skin edge + small wound",
}
CONDITION_TITLES = {"zebrafish_regenerating": "Zebrafish\nregenerating",
                    "mouse_regenerating": "Mouse\nregenerating",
                    "mouse_scarring": "Mouse\nscarring"}
COLOR_LIMIT = 4    # log2 changes beyond +-4 get the darkest colour


def heatmap_columns(growth_table):
    """One column per study and comparison, grouped by condition (zebrafish regenerating, mouse regenerating, mouse scarring)."""
    design = read_all_designs(sorted(growth_table["accession"].unique()))
    species = design.groupby("accession")["species"].first()
    table = growth_table[growth_table["cell_type"] != "other"].copy()
    table["outcome"] = table["comparison"].str.split("_").str[0]
    table["condition"] = table["accession"].map(species) + "_" + table["outcome"]
    table["column"] = [ARM_NAMES.get((accession, outcome), f"{accession} {outcome}")
                       for accession, outcome in zip(table["accession"], table["outcome"])]
    phase = table["comparison"].str.split("_").str[1].fillna("")
    table["column"] = (table["column"] + " " + phase).str.strip()     # only when SPLIT_BY_PHASE is True

    study_order = {accession: number for number, accession in enumerate(preprocess_data.ACCESSIONS)}
    columns = (table[["condition", "accession", "column"]].drop_duplicates()
               .assign(condition_order=lambda frame: frame["condition"].map(CONDITIONS.index),
                       study_order=lambda frame: frame["accession"].map(study_order))
               .sort_values(["condition_order", "study_order", "column"]))
    return table, columns


def plot_heatmaps(growth_table, file_name="raw_vs_sccoda_heatmaps.png"):
    """Raw change (left) and scCODA change (right) per study and cell type, like Figure 2 of the Milestone 2 report.

    Grey squares: cell type not found in that study (or used as the reference in both fits).
    Stars: scCODA is confident (a change in both fits with the same direction).
    """
    table, columns = heatmap_columns(growth_table)
    column_order = list(columns["column"])
    cell_types = sorted(table["cell_type"].unique())

    raw = table.pivot_table(index="cell_type", columns="column", values="raw_log2_change")
    sccoda = table.pivot_table(index="cell_type", columns="column", values="sccoda_log2_change")
    confident = table.pivot_table(index="cell_type", columns="column", values="confident", aggfunc="first")
    raw, sccoda, confident = [frame.reindex(index=cell_types, columns=column_order) for frame in (raw, sccoda, confident)]

    figure, axes = plt.subplots(1, 2, figsize=(1.1 * len(column_order) + 5, 0.42 * len(cell_types) + 3), sharey=True)
    color_map = plt.get_cmap("RdBu_r").copy()
    color_map.set_bad("#e5e7eb")
    conditions = list(columns["condition"])
    for axis, values, title in [(axes[0], raw, "raw change of the share (log2)"),
                                (axes[1], sccoda, "scCODA log2 change (\u2605 confident)")]:
        image = axis.imshow(np.ma.masked_invalid(values.values.astype(float)), cmap=color_map,
                            vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT, aspect="auto")
        axis.set_xticks(range(len(column_order)), column_order, rotation=90, fontsize=8)
        axis.set_yticks(range(len(cell_types)), cell_types, fontsize=8)
        axis.set_title(title, fontsize=10, pad=34)
        # white line between conditions, and the condition name above each group
        start = 0
        for number in range(1, len(conditions) + 1):
            if number == len(conditions) or conditions[number] != conditions[start]:
                if number < len(conditions):
                    axis.axvline(number - 0.5, color="white", linewidth=3)
                axis.text((start + number - 1) / 2, -0.7, CONDITION_TITLES.get(conditions[start], conditions[start]),
                          ha="center", va="bottom", fontsize=8, fontweight="bold")
                start = number
    for row in range(len(cell_types)):
        for column in range(len(column_order)):
            if confident.iloc[row, column] == True:
                axes[1].text(column, row, "\u2605", ha="center", va="center", fontsize=10, color="black")
    figure.colorbar(image, ax=axes, shrink=0.7, label=f"log2 change, injured vs uninjured (colour stops at \u00b1{COLOR_LIMIT})")

    folder = OUTPUT_FOLDER / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / file_name, dpi=200, bbox_inches="tight")
    print("Saved to", folder / file_name)
    return figure


CONDITION_COLORS = {"zebrafish_regenerating": "#1b7f74", "mouse_regenerating": "#2f6fbf", "mouse_scarring": "#c8632b"}


def plot_presence(growth_table, pooled_conditions, file_name="presence_per_study_and_pooled.png"):
    """Like the Q1 presence figure of Milestone 2.

    a) one dot per study and cell type: small grey dot = tested, no confident change; large coloured
       circle = confident change, coloured by the scCODA log2 change.
    b) the pooled change per condition with its 89% interval (filled = confident).
    """
    table, columns = heatmap_columns(growth_table)
    column_order = list(columns["column"])
    conditions = list(columns["condition"])
    cell_types = sorted(table["cell_type"].unique())

    figure, (left, right) = plt.subplots(1, 2, figsize=(1.0 * len(column_order) + 9, 0.5 * len(cell_types) + 3),
                                         gridspec_kw={"width_ratios": [max(len(column_order), 3), max(0.6 * len(column_order), 4)], "wspace": 0.45})
    x_position = {column: number for number, column in enumerate(column_order)}
    y_position = {cell_type: number for number, cell_type in enumerate(cell_types)}
    table["x"] = table["column"].map(x_position)
    table["y"] = table["cell_type"].map(y_position)

    tested = table[table["confident"] != True]
    left.scatter(tested["x"], tested["y"], s=18, color="#bdbdbd", zorder=2, label="tested, no confident change")
    confident = table[table["confident"] == True]
    image = left.scatter(confident["x"], confident["y"], s=120 + 80 * confident["sccoda_log2_change"].abs().clip(upper=COLOR_LIMIT),
                         c=confident["sccoda_log2_change"], cmap="RdBu_r", vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT,
                         edgecolor="black", linewidth=0.7, zorder=3, label="confident change (both references)")
    start = 0
    for number in range(1, len(conditions) + 1):
        if number == len(conditions) or conditions[number] != conditions[start]:
            if number < len(conditions):
                left.axvline(number - 0.5, color="#555555", linewidth=1)
            left.text((start + number - 1) / 2, -0.8, CONDITION_TITLES.get(conditions[start], conditions[start]),
                      ha="center", va="bottom", fontsize=9, fontweight="bold")
            start = number
    left.set_xticks(range(len(column_order)), column_order, rotation=60, ha="right", fontsize=9)
    left.set_yticks(range(len(cell_types)), cell_types, fontsize=9)
    left.set_xlim(-0.5, len(column_order) - 0.5)
    left.set_ylim(len(cell_types) - 0.5, -0.5)
    left.grid(color="#eeeeee", zorder=0)
    left.set_title("a   Per study", loc="left", fontweight="bold", pad=48)
    figure.colorbar(image, ax=left, shrink=0.6, label="scCODA log2 change\n(injured vs uninjured)")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)

    # b) pooled, one line per condition for each cell type in the pooled fit (species-only types are not in it)
    pooled_types = sorted(pooled_conditions["cell_type"].unique())
    for number, condition in enumerate(CONDITIONS):
        rows = pooled_conditions[pooled_conditions["comparison"] == condition].set_index("cell_type").reindex(pooled_types)
        y = np.arange(len(pooled_types)) + 0.25 * (number - 1)
        color = CONDITION_COLORS[condition]
        is_confident = (rows["confident"] == True).values
        right.hlines(y, rows["lower_89"], rows["upper_89"], color=color, linewidth=2, alpha=0.8)
        right.scatter(rows["sccoda_log2_change"][is_confident], y[is_confident], s=45, color=color, zorder=3,
                      label=condition.replace("_", ", "))
        right.scatter(rows["sccoda_log2_change"][~is_confident], y[~is_confident], s=45, color="white",
                      edgecolor=color, linewidth=1.5, zorder=3)
    right.axvline(0, color="#555555", linewidth=1)
    right.set_yticks(range(len(pooled_types)), pooled_types, fontsize=9)
    right.set_ylim(len(pooled_types) - 0.5, -0.5)
    right.grid(axis="x", color="#eeeeee")
    right.set_xlabel("pooled log2 change (89% interval)")
    right.set_title("b   Pooled per condition", loc="left", fontweight="bold", pad=48)
    right.legend(title="filled = confident", loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=8)

    folder = OUTPUT_FOLDER / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / file_name, dpi=200, bbox_inches="tight")
    print("Saved to", folder / file_name)
    return figure
