import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad

ACCESSIONS = [
    "GSE145980", "GSE137971", "GSE306419",
    "GSE153480", "GSE135985", "GSE155678",
]
MIN_GENES = 200
MAX_PERCENT_MITOCHONDRIAL = 20.0
MAX_PERCENT_MITOCHONDRIAL_BY_STUDY = {}
REMOVE_DOUBLETS = True
SEED = 0

REPOSITORY = Path(__file__).resolve().parents[2]
INPUT_FOLDER = REPOSITORY / "data" / "raw_counts"
OUTPUT_FOLDER = REPOSITORY / "data" / "preprocessed"
RESULTS_FOLDER = Path(__file__).resolve().parents[1] / "outputs"


def get_days(title, days_in_file):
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
    if accession == "GSE153480":
        if "Sham" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating" if "_P1_" in title else "scarring"
    if accession == "GSE135985":
        if "Dmp1" in title or title.startswith(("E11", "E14", "P3")):
            return "exclude", None
        if "Uninjured" in title:
            return "baseline", "uninjured"
        if title.startswith("Non_Regen"):
            return "injured", "scarring"
        return "injured", "regenerating"
    if accession == "GSE143888":
        if "Unamputated" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE145980":
        if not title.startswith("wt"):
            return "exclude", None
        if "unjuried" in title or "uninjured" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE137971":
        if title.startswith("preinjury"):
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE306419":
        if title.startswith("Unwounded"):
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE155678":
        if "tdTomato-ve" in title:
            return "exclude", None
        if "Uninj" in title:
            return "baseline", "uninjured"
        if "Center" in title:
            return "injured", "regenerating"
        return "injured", "scarring"
    return "exclude", None


def get_digestion_hours(accession, title):
    if accession != "GSE135985":
        return np.nan
    match = re.search(r"(?<!\d)([14])\s*_?h(?:r|our)?s?(?![a-z])", title, flags=re.I)
    return float(match.group(1)) if match else np.nan


def make_design(accession, adata):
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
            if phase == "resolution":
                role, outcome, phase = "exclude", None, None
        else:
            phase = None
        group = accession
        if accession == "GSE153480":
            group = accession + ("_P1" if "_P1_" in title else "_P8")
        rows.append(dict(accession=accession, species=adata.obs["species"].iloc[0],
                         tissue=adata.obs["tissue"].iloc[0], sample=sample, title=title, group=group,
                         role=role, outcome=outcome, days=days, phase=phase,
                         digestion_hours=get_digestion_hours(accession, title)))
    return pd.DataFrame(rows)


def add_qc_metrics(adata):
    adata.var["mitochondrial"] = adata.var_names.str.lower().str.startswith("mt-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mitochondrial"], percent_top=None, log1p=False, inplace=True)


def add_doublet_scores(adata):
    adata.obs["doublet_score"] = np.nan
    adata.obs["is_doublet"] = False
    for sample in adata.obs["sample"].unique():
        cells = adata.obs["sample"] == sample
        one_sample = adata[cells].copy()
        sc.pp.scrublet(one_sample, random_state=SEED, verbose=False)
        adata.obs.loc[cells, "doublet_score"] = one_sample.obs["doublet_score"].values
        adata.obs.loc[cells, "is_doublet"] = one_sample.obs["predicted_doublet"].values


def qc_summary(accession, adata, low_genes, high_mitochondrial, doublet, keep):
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


def preprocess_study(accession, path):
    adata = ad.read_h5ad(path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    design = make_design(accession, adata)
    cells_per_sample = adata.obs["sample"].value_counts()
    design["n_cells_in_file"] = design["sample"].map(cells_per_sample).values
    used_samples = design.loc[design["role"] != "exclude", "sample"]
    adata = adata[adata.obs["sample"].isin(used_samples)].copy()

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

    gene_info = pd.DataFrame(index=adata.var_names)
    gene_info["gene_symbol"] = adata.var_names
    if "gene_ids" in adata.var:
        gene_info["ensembl_id"] = adata.var["gene_ids"].astype(str).replace("nan", "")
    else:
        gene_info["ensembl_id"] = ""
    missing_id = (gene_info["ensembl_id"] == "") & adata.var_names.str.startswith("ENS")
    gene_info.loc[missing_id, "ensembl_id"] = gene_info.index[missing_id]

    result = ad.AnnData(X=adata.X.astype(np.float32), obs=cell_info, var=gene_info)
    result.layers["counts"] = result.X.copy()
    sc.pp.normalize_total(result, target_sum=1e4)
    sc.pp.log1p(result)
    result.strings_to_categoricals()
    return result, design, qc


def sample_table(design, qc):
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
    table = samples.groupby(by, dropna=False)[STEP_COLUMNS].sum().reset_index()
    table.insert(len(by), "n_samples", samples.groupby(by, dropna=False).size().values)
    total = table[["n_samples"] + STEP_COLUMNS].sum()
    total_row = {column: "" for column in by}
    total_row[by[0]] = "TOTAL"
    table.loc[len(table)] = {**total_row, **total}
    table["percent_kept"] = (100 * table["cells_kept"] / table["cells_in_file"]).round(1)
    return table


def current_settings(accession):
    return dict(code_version=2,
                min_genes=MIN_GENES,
                max_percent_mitochondrial=MAX_PERCENT_MITOCHONDRIAL_BY_STUDY.get(accession, MAX_PERCENT_MITOCHONDRIAL),
                remove_doublets=REMOVE_DOUBLETS,
                seed=SEED)


def run(accessions=ACCESSIONS, rerun=False):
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

    summaries = [pd.read_csv(per_study_folder / f"{accession}_summary.csv") for accession in accessions]
    designs = [pd.read_csv(per_study_folder / f"{accession}_design.csv") for accession in accessions]
    qc_tables = [pd.read_csv(per_study_folder / f"{accession}_qc.csv") for accession in accessions]
    pd.concat(summaries).to_csv(OUTPUT_FOLDER / "index.csv", index=False)
    pd.concat(designs).to_csv(OUTPUT_FOLDER / "design.csv", index=False)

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
    path = next(OUTPUT_FOLDER.glob(f"[!.]*_{accession}.h5ad"))
    return ad.read_h5ad(path)
