"""Step 0b: build the datasets.

Turns each study's GEO download (data/<species>_<tissue>_<GSE>/, from download_data.py)
into one AnnData file with the same layout for every study:

    data/raw_counts/<species>_<tissue>_<GSE>.h5ad
    data/raw_counts/index.csv        one row per study

Each file has raw counts in .X (cells x genes), gene symbols as var_names (var["gene_ids"]
holds Ensembl IDs where the file has them), and the same cell information for every study:
dataset, accession, study, species, tissue, sample, sample_title, condition, timepoint,
timepoint_days, age, outcome, use, barcode.

Nothing is filtered or normalised here; that is step 1. Only samples marked use=True in the
manifests are kept. This only needs to run once.

Usage:
    import build_datasets
    build_datasets.run()
"""
import re
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import io, sparse

import download_data
import preprocess_data

OUTPUT_FOLDER = preprocess_data.REPOSITORY / "data" / "raw_counts"

# How each study stores its counts (see the files in its download folder)
FILE_FORMAT = {
    "GSE145980": "one_table_for_all_samples",   # one csv per genotype; cells are named <sample title>_<barcode>
    "GSE137971": "table_per_sample",            # one dense csv per sample, genes x cells
    "GSE306419": "mtx",                         # matrix.mtx + barcodes + features per sample
    "GSE153480": "mtx",
    "GSE143888": "mtx",
    "GSE135985": "mtx_in_tar",                  # the mtx files are inside a .tar.gz per sample
    "GSE155678": "10x_h5",                      # Cell Ranger .h5 per sample
}
BARCODE = re.compile(r"[ACGTN]{8,}")


# ---------------- sample labels ----------------
def is_true(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def parse_days(time_point):
    """ "2dpw" -> 2, "0" -> 0, "12h" -> 0.5, "3wk" -> 21; anything else -> NaN."""
    match = re.match(r"^(\d+(?:\.\d+)?)\s*([a-z]*)$", str(time_point).strip().lower())
    if not match:
        return np.nan
    number, unit = float(match.group(1)), match.group(2)
    if unit == "" or unit.startswith("d"):
        return number
    if unit.startswith("h"):
        return number / 24
    if unit.startswith("w"):
        return number * 7
    return np.nan


def sample_labels(accession):
    """Title, use, condition, time point and age for each sample. Rows checked in sample_annotations.csv win."""
    samples = pd.read_csv(download_data.MANIFEST_FOLDER / "manifest_samples.csv", dtype=str, keep_default_na=False)
    samples = samples[samples["accession"] == accession].set_index("sample_id")
    labels = pd.DataFrame(index=samples.index)
    labels["sample_title"] = samples["title"]
    # ATAC samples are never used (scRNA-seq only)
    labels["use"] = samples["use"].map(is_true) & ~samples["library_strategy"].str.upper().str.contains("ATAC")
    labels["condition"] = samples["condition_guess"]
    labels["timepoint"] = samples["timepoint_guess"]
    # age from the GEO characteristics, e.g. "age: 6 weeks old" or "surgery performed at developmental age: P1"
    labels["age"] = samples["characteristics_ch1"].str.extract(r"(?:^|;\s*)[^;:]*\bage:\s*([^;]+)", flags=re.I)[0]
    labels["age"] = labels["age"].fillna("").str.strip()

    annotation_file = download_data.MANIFEST_FOLDER / "sample_annotations.csv"
    if annotation_file.exists():
        annotations = pd.read_csv(annotation_file, dtype=str, keep_default_na=False)
        annotations = annotations[annotations["accession"] == accession].drop_duplicates("sample_id")
        for _, row in annotations.iterrows():
            if row["sample_id"] in labels.index and is_true(row.get("checked", "")):
                for column in ["condition", "timepoint", "age"]:
                    labels.loc[row["sample_id"], column] = row.get(column, "")
                labels.loc[row["sample_id"], "use"] = is_true(row.get("use", "True"))
    labels["timepoint_days"] = labels["timepoint"].map(parse_days)
    return labels


# ---------------- readers, one per file format ----------------
def read_mtx(files):
    """matrix.mtx + barcodes + genes/features files of one sample."""
    names = {file: file.name.lower() for file in files if not file.name.startswith("._")}
    matrix = next(file for file, name in names.items() if re.search(r"matrix\.mtx(\.gz)?$", name))
    barcodes = next(file for file, name in names.items() if "barcodes" in name)
    features = next(file for file, name in names.items() if re.search(r"(features|genes)\.tsv(\.gz)?$", name))

    genes = pd.read_csv(features, sep="\t", header=None, dtype=str)
    cells = pd.read_csv(barcodes, sep="\t", header=None, dtype=str)[0].values
    counts = sparse.csr_matrix(io.mmread(matrix)).T.tocsr()      # the file is genes x cells
    gene_info = pd.DataFrame({"gene_ids": genes[0].values}, index=pd.Index(genes[1].values, dtype=str))
    adata = ad.AnnData(X=counts.astype(np.float32), obs=pd.DataFrame(index=pd.Index(cells, dtype=str)), var=gene_info)
    if genes.shape[1] > 2:                                        # keep gene expression, drop antibodies or peaks
        adata = adata[:, (genes[2] == "Gene Expression").values].copy()
    adata.var_names_make_unique()
    return adata


def read_mtx_in_tar(files):
    archive = next(file for file in files if file.name.endswith((".tar.gz", ".tgz", ".tar")))
    temporary_folder = Path(tempfile.mkdtemp())
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(temporary_folder, filter="data")
        return read_mtx([file for file in temporary_folder.rglob("*") if file.is_file()])
    finally:
        shutil.rmtree(temporary_folder, ignore_errors=True)


def read_10x_h5(files):
    adata = sc.read_10x_h5(next(file for file in files if file.name.endswith(".h5")), gex_only=True)
    adata.var_names_make_unique()
    return adata


def read_table(path):
    """Dense count table. The cells are whichever side has the barcodes.

    The table is read 2,000 rows at a time and stored as a sparse matrix,
    because the full dense table can be larger than the computer's memory.
    """
    row_names, blocks = [], []
    for chunk in pd.read_csv(path, index_col=0, chunksize=2000):
        row_names.extend(chunk.index.astype(str))
        blocks.append(sparse.csr_matrix(chunk.to_numpy(dtype=np.float32)))
    column_names = chunk.columns.astype(str)
    counts = sparse.vstack(blocks).tocsr()

    columns_are_barcodes = pd.Series(column_names[:200]).str.contains(BARCODE).mean()
    rows_are_barcodes = pd.Series(row_names[:200]).str.contains(BARCODE).mean()
    if columns_are_barcodes > rows_are_barcodes:                  # genes were rows
        counts, cells, genes = counts.T.tocsr(), column_names, row_names
    else:
        cells, genes = row_names, column_names
    adata = ad.AnnData(X=counts, obs=pd.DataFrame(index=pd.Index(cells, dtype=str)),
                       var=pd.DataFrame(index=pd.Index(genes, dtype=str)))
    adata.var_names_make_unique()
    return adata


def read_table_per_sample(files):
    return read_table(next(file for file in files if re.search(r"\.(csv|tsv|txt)(\.gz)?$", file.name)))


def split_by_title(adata, labels):
    """Cells are named <sample title>_<barcode>: find each cell's sample from its name."""
    titles = sorted(labels["sample_title"].str.lower(), key=len, reverse=True)
    sample_of_title = dict(zip(labels["sample_title"].str.lower(), labels.index))
    samples = []
    for cell in adata.obs_names.str.lower():
        match = next((t for t in titles if cell.startswith((t + "_", t + "-", t + "."))), None)
        samples.append(sample_of_title[match] if match else "")
    adata.obs["sample"] = samples
    adata.obs["barcode"] = [re.split(r"[_.-]", cell)[-1] for cell in adata.obs_names]
    return adata[adata.obs["sample"] != ""].copy()


ENSEMBL_ID = re.compile(r"^ENS[A-Z]*G\d{6,}")


def ensembl_to_symbol(species):
    """Ensembl ID -> gene symbol, read from the features/genes files of the other studies of this species."""
    symbols = {}
    for accession, info in download_data.DATASETS.items():
        if info["species"] != species or not download_data.study_folder(accession).exists():
            continue
        for file in download_data.study_folder(accession).rglob("*.tsv*"):
            if re.search(r"(features|genes)\.tsv(\.gz)?$", file.name.lower()) and not file.name.startswith("._"):
                genes = pd.read_csv(file, sep="\t", header=None, dtype=str, usecols=[0, 1])
                symbols.update(zip(genes[0], genes[1]))
    return symbols


def use_gene_symbols(adata, species):
    """If most genes are named by Ensembl ID, rename them to gene symbols (the IDs are kept in var["gene_ids"])."""
    if pd.Series(adata.var_names).str.match(ENSEMBL_ID).mean() <= 0.5:
        return adata
    symbols = ensembl_to_symbol(species)
    gene_ids = adata.var_names.astype(str)
    gene_symbols = [symbols.get(gene_id, gene_id) for gene_id in gene_ids]
    print(f"  renamed Ensembl IDs to gene symbols ({100 * np.isin(gene_ids, list(symbols)).mean():.1f}% found)")

    # several IDs can have the same symbol: add their counts together
    position, unique_symbols = pd.factorize(pd.Index(gene_symbols))
    combine = sparse.csr_matrix((np.ones(len(position), dtype=np.float32), (np.arange(len(position)), position)))
    first_id = pd.Series(gene_ids).groupby(position).first().values
    return ad.AnnData(X=(adata.X @ combine).tocsr(), obs=adata.obs,
                      var=pd.DataFrame({"gene_ids": first_id}, index=unique_symbols.astype(str)))


# ---------------- one study ----------------
def build_study(accession):
    info = download_data.DATASETS[accession]
    folder = download_data.study_folder(accession)
    labels = sample_labels(accession)
    used = labels[labels["use"]]
    file_format = FILE_FORMAT[accession]

    parts = []
    if file_format == "one_table_for_all_samples":
        for table_file in sorted(folder.glob("*.csv*")):
            parts.append(split_by_title(read_table(table_file), used))
    else:
        reader = {"mtx": read_mtx, "mtx_in_tar": read_mtx_in_tar, "10x_h5": read_10x_h5,
                  "table_per_sample": read_table_per_sample}[file_format]
        for sample in used.index:
            files = sorted(file for file in (folder / sample).glob("*") if file.is_file())
            part = reader(files)
            part.obs["barcode"] = part.obs_names.astype(str)
            part.obs["sample"] = sample
            parts.append(part)

    adata = ad.concat(parts, join="outer", merge="first", fill_value=0) if len(parts) > 1 else parts[0]
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)
    adata = use_gene_symbols(adata, info["species"])

    sample = adata.obs["sample"].astype(str)
    adata.obs["dataset"] = f"{info['species']}_{info['tissue']}_{accession}"
    adata.obs["accession"] = accession
    adata.obs["study"] = info["study"]
    adata.obs["species"] = info["species"]
    adata.obs["tissue"] = info["tissue"]
    adata.obs["assay"] = "scRNA-seq"
    for column in ["sample_title", "condition", "timepoint", "timepoint_days", "age", "use"]:
        adata.obs[column] = sample.map(labels[column]).values
    adata.obs["outcome"] = info["outcome"]
    columns = ["dataset", "accession", "study", "species", "tissue", "assay", "sample", "sample_title", "condition",
               "timepoint", "timepoint_days", "age", "outcome", "use", "barcode"]
    adata.obs = adata.obs[columns]
    adata.obs_names = (sample + "_" + adata.obs["barcode"].astype(str)).values
    if "gene_ids" in adata.var:
        adata.var = adata.var[["gene_ids"]].fillna("").astype(str)
    else:
        adata.var = pd.DataFrame(index=adata.var_names)
    adata.uns = {"built_by": "build_datasets.py", "built_on": time.strftime("%Y-%m-%d %H:%M"),
                 "file_format": file_format}
    return adata


# ---------------- all studies ----------------
def run(accessions=list(download_data.DATASETS), rerun=False):
    """Build every study. Studies whose file already exists are kept unless rerun=True."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    rows = []
    for accession in accessions:
        info = download_data.DATASETS[accession]
        file_name = f"{info['species']}_{info['tissue']}_{accession}.h5ad"
        output_file = OUTPUT_FOLDER / file_name
        if output_file.exists() and not rerun:
            print(f"{accession}: already built, using the saved file")
            adata = ad.read_h5ad(output_file, backed="r")
        else:
            adata = build_study(accession)
            adata.write_h5ad(output_file, compression="gzip")
        first_cells = sparse.csr_matrix(adata.X[:2000])
        whole_numbers = bool(np.all(np.mod(first_cells.data, 1) == 0))
        rows.append(dict(accession=accession, species=info["species"], tissue=info["tissue"], study=info["study"],
                         outcome=info["outcome"], path=f"data/raw_counts/{file_name}", status="ok",
                         n_cells=adata.n_obs, n_genes=adata.n_vars, n_samples=adata.obs["sample"].nunique(),
                         counts_are_whole_numbers=whole_numbers))
        print(f"{accession}: {adata.n_obs} cells x {adata.n_vars} genes, {adata.obs['sample'].nunique()} samples")
        if adata.isbacked:
            adata.file.close()
    index = pd.DataFrame(rows)
    index_file = OUTPUT_FOLDER / "index.csv"
    if index_file.exists():                                       # keep the rows of studies not built this time
        old_index = pd.read_csv(index_file)
        index = pd.concat([old_index[~old_index["accession"].isin(accessions)], index], ignore_index=True)
    index.to_csv(index_file, index=False)
    print("Saved to", OUTPUT_FOLDER)
    return index
