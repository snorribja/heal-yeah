"""Step 1: preprocess the data.

Reads the raw-count file of each study from data/raw_counts/ (step 0) and writes a cleaned
version to data/preprocessed/:

    <species>_<tissue>_<GSE>.h5ad   one file per study
    design.csv                      one row per sample (group, role, outcome, day, phase)
    qc_per_sample.csv               cells removed at each step, per sample
    qc_per_group.csv                the same, per treatment group (dataset, group, outcome, phase)
    qc_per_dataset.csv              the same, per dataset, with a total row
    per_study/                      the same tables for each study, plus the settings used

Each output file has raw counts in layers["counts"] and log-normalised values in .X.
Results are saved with the settings used. Running again with the same settings loads
the saved results; changing a setting recomputes the studies it affects.

Usage:
    import preprocess_data
    preprocess_data.run()                       # all 7 studies (reuses saved results when nothing changed)
    adata = preprocess_data.load("GSE306419")
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad

# ---------------- settings ----------------
ACCESSIONS = [
    "GSE145980", "GSE137971", "GSE306419",              # zebrafish heart, fin, skin
    "GSE153480", "GSE135985", "GSE155678",               # mouse heart, digit tip (Storer), skin
    # "GSE143888",                                      # mouse digit tip (Johnson): left out for now, Storer has both outcomes
]
MIN_GENES = 200                          # remove cells with fewer detected genes
MAX_PERCENT_MITOCHONDRIAL = 20.0         # remove cells with a higher mitochondrial share (%)
MAX_PERCENT_MITOCHONDRIAL_BY_STUDY = {}  # exceptions, e.g. {"GSE145980": 30.0}
REMOVE_DOUBLETS = True                   # Scrublet, run per sample
SEED = 0

REPOSITORY = Path(__file__).resolve().parents[3]   # src/milestone3/modules/ -> repository root
INPUT_FOLDER = REPOSITORY / "data" / "raw_counts"
OUTPUT_FOLDER = REPOSITORY / "data" / "preprocessed"
RESULTS_FOLDER = Path(__file__).resolve().parents[1] / "outputs"   # analysis results; data/ holds only the datasets


# ---------------- sample design ----------------
def get_days(title, days_in_file):
    """Days after injury: from the file if set, otherwise read from the sample title."""
    if not pd.isna(days_in_file):
        return float(days_in_file)
    match = re.search(r"(\d+)\s*_?(?:2_)?\s*(?:dpa|dpi|dpw|DPA|DPI|d\b)", title)
    return float(match.group(1)) if match else np.nan


def get_phase(days):
    if days <= 3:
        return "early"
    if days <= 10:
        return "mid"
    if days <= 21:
        return "late"
    return "resolution"


def get_role(accession, title):
    """Return (role, outcome) for one sample.

    role is "baseline" (uninjured), "injured" or "exclude".
    outcome is "uninjured", "regenerating" or "scarring".
    """
    if accession == "GSE153480":                  # mouse heart: P1 regenerates, P8 scars
        if "Sham" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating" if "_P1_" in title else "scarring"
    if accession == "GSE135985":                  # Storer digit tip
        if "Dmp1" in title or title.startswith(("E11", "E14", "P3")):
            return "exclude", None               # lineage-traced and developmental samples
        if "Uninjured" in title:
            return "baseline", "uninjured"
        if title.startswith("Non_Regen"):
            return "injured", "scarring"         # proximal amputation
        return "injured", "regenerating"         # distal amputation
    if accession == "GSE143888":                  # Johnson digit tip
        if "Unamputated" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE145980":                  # zebrafish heart, wild type only
        if not title.startswith("wt"):
            return "exclude", None
        if "unjuried" in title or "uninjured" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE137971":                  # zebrafish fin
        if title.startswith("preinjury"):
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE306419":                  # zebrafish skin
        if title.startswith("Unwounded"):
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE155678":                  # mouse skin, tdTomato+ fibroblast lineage only
        if "tdTomato-ve" in title:
            return "exclude", None
        if "Uninj" in title:
            return "baseline", "uninjured"
        if "Center" in title:
            return "injured", "regenerating"     # large wound centre
        return "injured", "scarring"             # wound periphery or small wound
    return "exclude", None


def get_digestion_hours(accession, title):
    """Storer samples were digested for 1 h or 4 h; NaN for other studies."""
    if accession != "GSE135985":
        return np.nan
    match = re.search(r"(?<!\d)([14])\s*_?h(?:r|our)?s?(?![a-z])", title, flags=re.I)
    return float(match.group(1)) if match else np.nan


def make_design(accession, adata):
    """One row per sample of one study."""
    samples = adata.obs.groupby("sample", observed=True)[["sample_title", "timepoint_days"]].first()
    rows = []
    for sample, (title, days_in_file) in samples.iterrows():
        title = str(title)
        days = get_days(title, days_in_file)
        role, outcome = get_role(accession, title)
        if role == "baseline":
            days, phase = 0.0, "uninjured"
        elif role == "injured":
            phase = get_phase(days)
            if phase == "resolution":            # Storer 28 and 56 dpa
                role, outcome, phase = "exclude", None, None
        else:
            phase = None
        # P1 and P8 mouse hearts each have their own uninjured (sham) samples
        group = accession
        if accession == "GSE153480":
            group = accession + ("_P1" if "_P1_" in title else "_P8")
        rows.append(dict(accession=accession, species=adata.obs["species"].iloc[0],
                         tissue=adata.obs["tissue"].iloc[0], sample=sample, title=title, group=group,
                         role=role, outcome=outcome, days=days, phase=phase,
                         digestion_hours=get_digestion_hours(accession, title)))
    return pd.DataFrame(rows)


# ---------------- quality control ----------------
def add_qc_metrics(adata):
    adata.var["mitochondrial"] = adata.var_names.str.lower().str.startswith("mt-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mitochondrial"], percent_top=None, log1p=False, inplace=True)


def add_doublet_scores(adata):
    """Run Scrublet on each sample separately."""
    adata.obs["doublet_score"] = np.nan
    adata.obs["is_doublet"] = False
    for sample in adata.obs["sample"].unique():
        cells = adata.obs["sample"] == sample
        one_sample = adata[cells].copy()
        sc.pp.scrublet(one_sample, random_state=SEED, verbose=False)
        adata.obs.loc[cells, "doublet_score"] = one_sample.obs["doublet_score"].values
        adata.obs.loc[cells, "is_doublet"] = one_sample.obs["predicted_doublet"].values


def qc_summary(accession, adata, low_genes, high_mitochondrial, doublet, keep):
    """Cells removed per sample by each filter, applied in order.

    A cell that fails several filters is counted only at the first one
    (low genes, then high mitochondrial, then doublet), so the numbers add up.
    """
    cells = pd.DataFrame({"sample": adata.obs["sample"].astype(str).values,
                          "low_genes": low_genes,
                          "high_mitochondrial": high_mitochondrial & ~low_genes,
                          "doublet": doublet & ~low_genes & ~high_mitochondrial,
                          "keep": keep})
    table = cells.groupby("sample").agg(cells_before=("keep", "size"),
                                        removed_low_genes=("low_genes", "sum"),
                                        removed_high_mitochondrial=("high_mitochondrial", "sum"),
                                        removed_doublets=("doublet", "sum"),
                                        cells_after=("keep", "sum")).reset_index()
    table["percent_kept"] = (100 * table["cells_after"] / table["cells_before"]).round(1)
    table.insert(0, "accession", accession)
    return table


# ---------------- one study ----------------
def preprocess_study(accession, path):
    adata = ad.read_h5ad(path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    # 1. sample design: drop excluded samples
    design = make_design(accession, adata)
    cells_per_sample = adata.obs["sample"].value_counts()
    design["n_cells_in_file"] = design["sample"].map(cells_per_sample).values
    used_samples = design.loc[design["role"] != "exclude", "sample"]
    adata = adata[adata.obs["sample"].isin(used_samples)].copy()

    # 2. quality control
    add_qc_metrics(adata)
    if REMOVE_DOUBLETS:
        add_doublet_scores(adata)
    else:
        adata.obs["doublet_score"] = np.nan
        adata.obs["is_doublet"] = False
    max_percent_mitochondrial = MAX_PERCENT_MITOCHONDRIAL_BY_STUDY.get(accession, MAX_PERCENT_MITOCHONDRIAL)
    low_genes = (adata.obs["n_genes_by_counts"] < MIN_GENES).values
    high_mitochondrial = (adata.obs["pct_counts_mitochondrial"] > max_percent_mitochondrial).values
    doublet = adata.obs["is_doublet"].values.astype(bool)
    keep = ~(low_genes | high_mitochondrial | doublet)
    qc = qc_summary(accession, adata, low_genes, high_mitochondrial, doublet, keep)
    adata = adata[keep].copy()

    # 3. shared cell information
    design_by_sample = design.set_index("sample")
    sample = adata.obs["sample"].astype(str)
    cell_info = pd.DataFrame(index=adata.obs_names)
    cell_info["species"] = adata.obs["species"].astype(str)
    cell_info["tissue"] = adata.obs["tissue"].astype(str)
    cell_info["study"] = accession
    cell_info["sample"] = sample
    cell_info["sample_title"] = adata.obs["sample_title"].astype(str)
    cell_info["group"] = sample.map(design_by_sample["group"])
    cell_info["injured"] = sample.map(design_by_sample["role"]) == "injured"
    cell_info["outcome"] = sample.map(design_by_sample["outcome"])
    cell_info["days"] = sample.map(design_by_sample["days"])
    cell_info["phase"] = sample.map(design_by_sample["phase"])
    cell_info["digestion_hours"] = sample.map(design_by_sample["digestion_hours"])
    cell_info["n_genes"] = adata.obs["n_genes_by_counts"].values
    cell_info["total_counts"] = adata.obs["total_counts"].values
    cell_info["percent_mitochondrial"] = adata.obs["pct_counts_mitochondrial"].values
    cell_info["doublet_score"] = adata.obs["doublet_score"].values

    # 4. gene information (genes without a symbol are named by their Ensembl ID)
    gene_info = pd.DataFrame(index=adata.var_names)
    gene_info["gene_symbol"] = adata.var_names
    if "gene_ids" in adata.var:
        gene_info["ensembl_id"] = adata.var["gene_ids"].astype(str).replace("nan", "")
    else:
        gene_info["ensembl_id"] = ""
    missing_id = (gene_info["ensembl_id"] == "") & adata.var_names.str.startswith("ENS")
    gene_info.loc[missing_id, "ensembl_id"] = gene_info.index[missing_id]

    # 5. keep raw counts, log-normalise .X
    result = ad.AnnData(X=adata.X.astype(np.float32), obs=cell_info, var=gene_info)
    result.layers["counts"] = result.X.copy()
    sc.pp.normalize_total(result, target_sum=1e4)
    sc.pp.log1p(result)
    result.strings_to_categoricals()
    return result, design, qc


# ---------------- all studies ----------------
def sample_table(design, qc):
    """Cells removed at each step for every sample of one study, including excluded samples."""
    table = design[["accession", "species", "tissue", "sample", "title", "group", "role", "outcome",
                    "phase", "days", "n_cells_in_file"]].merge(qc.drop(columns="accession"), on="sample", how="left")
    excluded = table["role"] == "exclude"
    table["removed_excluded_sample"] = np.where(excluded, table["n_cells_in_file"], 0)
    for column in ["removed_low_genes", "removed_high_mitochondrial", "removed_doublets", "cells_after"]:
        table[column] = table[column].fillna(0).astype(int)
    table = table.rename(columns={"n_cells_in_file": "cells_in_file", "cells_after": "cells_kept"})
    table["percent_kept"] = (100 * table["cells_kept"] / table["cells_in_file"]).round(1)
    info_columns = ["accession", "species", "tissue", "sample", "title", "group", "role", "outcome", "phase", "days"]
    return table[info_columns + STEP_COLUMNS + ["percent_kept"]]


STEP_COLUMNS = ["cells_in_file", "removed_excluded_sample", "removed_low_genes",
                "removed_high_mitochondrial", "removed_doublets", "cells_kept"]


def summarize(samples, by):
    """Add up the cells removed at each step over the samples in each group of `by`, plus a total row."""
    table = samples.groupby(by, dropna=False)[STEP_COLUMNS].sum().reset_index()
    table.insert(len(by), "n_samples", samples.groupby(by, dropna=False).size().values)
    total = table[["n_samples"] + STEP_COLUMNS].sum()
    total_row = {column: "" for column in by}
    total_row[by[0]] = "TOTAL"
    table.loc[len(table)] = {**total_row, **total}
    table["percent_kept"] = (100 * table["cells_kept"] / table["cells_in_file"]).round(1)
    return table


def current_settings(accession):
    """The settings that decide the result for one study. Saved next to the results."""
    return dict(code_version=2,     # raise this when the code changes how results are made
                min_genes=MIN_GENES,
                max_percent_mitochondrial=MAX_PERCENT_MITOCHONDRIAL_BY_STUDY.get(accession, MAX_PERCENT_MITOCHONDRIAL),
                remove_doublets=REMOVE_DOUBLETS,
                seed=SEED)


def run(accessions=ACCESSIONS, rerun=False):
    """Preprocess every study the same way and save the results.

    If a study's results were already saved with the same settings, they are loaded
    from disk instead of being computed again. If any setting changed, the study is
    preprocessed again automatically. rerun=True recomputes everything regardless.
    """
    index = pd.read_csv(INPUT_FOLDER / "index.csv")
    index = index[index["status"] == "ok"].set_index("accession")
    per_study_folder = OUTPUT_FOLDER / "per_study"
    per_study_folder.mkdir(parents=True, exist_ok=True)

    for accession in accessions:
        file_name = Path(index.loc[accession, "path"]).name
        output_file = OUTPUT_FOLDER / file_name
        design_file = per_study_folder / f"{accession}_design.csv"
        qc_file = per_study_folder / f"{accession}_qc.csv"
        summary_file = per_study_folder / f"{accession}_summary.csv"
        settings_file = per_study_folder / f"{accession}_settings.json"

        saved_settings = json.loads(settings_file.read_text()) if settings_file.exists() else None
        all_files_saved = all(f.exists() for f in [output_file, design_file, qc_file, summary_file])
        if all_files_saved and saved_settings == current_settings(accession) and not rerun:
            print(f"{accession}: using saved results (same settings)")
            continue

        adata, design, qc = preprocess_study(accession, INPUT_FOLDER / file_name)
        adata.write_h5ad(output_file, compression="gzip")
        design.to_csv(design_file, index=False)
        qc.to_csv(qc_file, index=False)
        summary = pd.DataFrame([dict(accession=accession, species=adata.obs["species"].iloc[0],
                                     tissue=adata.obs["tissue"].iloc[0], path=f"data/preprocessed/{file_name}",
                                     n_cells=adata.n_obs, n_genes=adata.n_vars,
                                     n_samples=adata.obs["sample"].nunique())])
        summary.to_csv(summary_file, index=False)
        settings_file.write_text(json.dumps(current_settings(accession), indent=1))
        print(f"{accession}: {qc['cells_before'].sum()} -> {adata.n_obs} cells")

    # combined tables over the studies in this run
    summaries = [pd.read_csv(per_study_folder / f"{accession}_summary.csv") for accession in accessions]
    designs = [pd.read_csv(per_study_folder / f"{accession}_design.csv") for accession in accessions]
    qc_tables = [pd.read_csv(per_study_folder / f"{accession}_qc.csv") for accession in accessions]
    pd.concat(summaries).to_csv(OUTPUT_FOLDER / "index.csv", index=False)
    pd.concat(designs).to_csv(OUTPUT_FOLDER / "design.csv", index=False)

    # cells removed at each step, per sample, per treatment group and per dataset
    samples = pd.concat([sample_table(design, qc) for design, qc in zip(designs, qc_tables)])
    samples["dataset"] = samples["species"] + " " + samples["tissue"]
    samples["outcome"] = samples["outcome"].fillna("excluded")
    samples["phase"] = samples["phase"].fillna("")
    by_group = summarize(samples, ["accession", "dataset", "group", "outcome", "phase"])
    by_dataset = summarize(samples, ["accession", "dataset"])
    samples.to_csv(OUTPUT_FOLDER / "qc_per_sample.csv", index=False)
    by_group.to_csv(OUTPUT_FOLDER / "qc_per_group.csv", index=False)
    by_dataset.to_csv(OUTPUT_FOLDER / "qc_per_dataset.csv", index=False)

    print("\nCells removed at each step, per dataset (a cell is counted at the first filter it fails):")
    print(by_dataset.to_string(index=False))
    print("\nSaved to", OUTPUT_FOLDER, "(also qc_per_sample.csv and qc_per_group.csv)")
    return by_dataset


def load(accession):
    """Read one preprocessed study back."""
    path = next(OUTPUT_FOLDER.glob(f"[!.]*_{accession}.h5ad"))   # [!.] skips macOS "._" copies
    return ad.read_h5ad(path)
