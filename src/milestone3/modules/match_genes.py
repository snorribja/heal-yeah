"""Step 2: match genes across species.

Zebrafish and mouse genes have different names, so the studies can only be combined
after the zebrafish genes are put on mouse gene names. This uses the ZFIN
zebrafish-mouse ortholog table.

For each zebrafish gene the match type is one of:
    one_to_one        one zebrafish gene <-> one mouse gene
    copies_combined   two or more zebrafish copies of one mouse gene; their counts are added
    ambiguous         one zebrafish gene matches several mouse genes; left out of the shared genes,
                      but listed for step 6 together with the no_match genes
    no_match          no mouse gene; left out of the shared genes, but listed for step 6

Reads data/preprocessed/ (step 1) and writes data/matched/:
    <species>_<tissue>_<GSE>.h5ad   every study on the same mouse genes, in the same order
    gene_table.csv                  every zebrafish gene with its mouse gene and match type
    zebrafish_only_genes.csv        zebrafish genes with no single mouse match (no_match and ambiguous)
    index.csv                       one row per study

Each output file has raw counts in layers["counts"] and log-normalised values in .X,
with the same cell information as step 1.

Usage:
    import match_genes
    match_genes.run()
    adata = match_genes.load("GSE306419")
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import sparse

import preprocess_data

# ---------------- settings ----------------
ZFIN_URL = "https://zfin.org/downloads/mouse_orthos.txt"
ZFIN_FILE = preprocess_data.REPOSITORY / "data" / "reference" / "zfin_mouse_orthologs.txt"
INPUT_FOLDER = preprocess_data.OUTPUT_FOLDER
OUTPUT_FOLDER = preprocess_data.REPOSITORY / "data" / "matched"


# ---------------- gene pairs ----------------
def read_zfin_table():
    """Zebrafish-mouse ortholog pairs from ZFIN (downloaded once, then read from disk)."""
    if not ZFIN_FILE.exists():
        ZFIN_FILE.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", ZFIN_URL)
        urllib.request.urlretrieve(ZFIN_URL, ZFIN_FILE)
    # No header line. Column 1 is the zebrafish symbol and column 3 the mouse symbol;
    # each pair appears once per piece of evidence, so duplicates are dropped.
    table = pd.read_csv(ZFIN_FILE, sep="\t", header=None, usecols=[1, 3], dtype=str, comment="#")
    table.columns = ["zebrafish_gene", "mouse_gene"]
    return table.dropna().drop_duplicates()


def ortholog_pairs(zebrafish_genes, mouse_genes):
    """ZFIN pairs where both genes are measured in our data."""
    pairs = read_zfin_table()
    # Match on lower case, because a few zebrafish genes in our files are written in capitals.
    zebrafish_by_lower = {gene.lower(): gene for gene in zebrafish_genes}
    mouse_by_lower = {gene.lower(): gene for gene in mouse_genes}
    pairs["zebrafish_gene"] = pairs["zebrafish_gene"].str.lower().map(zebrafish_by_lower)
    pairs["mouse_gene"] = pairs["mouse_gene"].str.lower().map(mouse_by_lower)
    return pairs.dropna().drop_duplicates()


def make_gene_table(zebrafish_genes, mouse_genes):
    """One row per zebrafish gene: its mouse gene (if any) and the match type."""
    pairs = ortholog_pairs(zebrafish_genes, mouse_genes)

    mouse_partners = pairs.groupby("zebrafish_gene")["mouse_gene"].unique()
    zebrafish_per_mouse = pairs.groupby("mouse_gene")["zebrafish_gene"].nunique()

    rows = []
    for gene in sorted(zebrafish_genes):
        if gene not in mouse_partners.index:
            rows.append(dict(zebrafish_gene=gene, mouse_gene="", match_type="no_match"))
            continue
        partners = mouse_partners[gene]
        if len(partners) > 1:
            rows.append(dict(zebrafish_gene=gene, mouse_gene=";".join(sorted(partners)), match_type="ambiguous"))
        elif zebrafish_per_mouse[partners[0]] == 1:
            rows.append(dict(zebrafish_gene=gene, mouse_gene=partners[0], match_type="one_to_one"))
        else:
            rows.append(dict(zebrafish_gene=gene, mouse_gene=partners[0], match_type="copies_combined"))
    return pd.DataFrame(rows)


# ---------------- convert one study ----------------
def to_mouse_genes(adata, gene_table, shared_genes):
    """Put a zebrafish study on mouse genes: add up the counts of zebrafish copies of each mouse gene."""
    used = gene_table[gene_table["match_type"].isin(["one_to_one", "copies_combined"])
                      & gene_table["mouse_gene"].isin(shared_genes)
                      & gene_table["zebrafish_gene"].isin(adata.var_names)]
    zebrafish_position = pd.Series(range(adata.n_vars), index=adata.var_names)
    mouse_position = pd.Series(range(len(shared_genes)), index=shared_genes)
    # matrix with a 1 where zebrafish gene (row) belongs to mouse gene (column)
    combine = sparse.csr_matrix((np.ones(len(used), dtype=np.float32),
                                 (zebrafish_position[used["zebrafish_gene"]].values,
                                  mouse_position[used["mouse_gene"]].values)),
                                shape=(adata.n_vars, len(shared_genes)))
    return sparse.csr_matrix(adata.layers["counts"] @ combine)


def make_matched_study(adata, counts, gene_info):
    result = ad.AnnData(X=counts.astype(np.float32), obs=adata.obs.copy(), var=gene_info.copy())
    result.layers["counts"] = result.X.copy()
    sc.pp.normalize_total(result, target_sum=1e4)
    sc.pp.log1p(result)
    return result


# ---------------- all studies ----------------
def run(accessions=preprocess_data.ACCESSIONS):
    """Match genes for every study and save the results."""
    index = pd.read_csv(INPUT_FOLDER / "index.csv").set_index("accession")
    output_folder = OUTPUT_FOLDER
    output_folder.mkdir(parents=True, exist_ok=True)

    # 1. genes measured in each study (read without loading the expression values)
    genes_by_study, species_by_study = {}, {}
    for accession in accessions:
        adata = ad.read_h5ad(preprocess_data.REPOSITORY / index.loc[accession, "path"], backed="r")
        genes_by_study[accession] = set(adata.var_names)
        species_by_study[accession] = index.loc[accession, "species"]
        adata.file.close()
    zebrafish_studies = [a for a in accessions if species_by_study[a] == "zebrafish"]
    mouse_studies = [a for a in accessions if species_by_study[a] == "mouse"]
    zebrafish_genes = set().union(*[genes_by_study[a] for a in zebrafish_studies])
    mouse_genes = set().union(*[genes_by_study[a] for a in mouse_studies])

    # 2. match zebrafish genes to mouse genes
    gene_table = make_gene_table(zebrafish_genes, mouse_genes)
    matched = gene_table[gene_table["match_type"].isin(["one_to_one", "copies_combined"])]

    # 3. keep the mouse genes that every study measures
    #    (a zebrafish study counts as measuring a mouse gene if it has at least one of its copies)
    shared_genes = set(matched["mouse_gene"])
    for accession in mouse_studies:
        shared_genes &= genes_by_study[accession]
    for accession in zebrafish_studies:
        shared_genes &= set(matched.loc[matched["zebrafish_gene"].isin(genes_by_study[accession]), "mouse_gene"])
    shared_genes = sorted(shared_genes)

    gene_info = pd.DataFrame(index=pd.Index(shared_genes, name="mouse_gene"))
    copies = matched[matched["mouse_gene"].isin(shared_genes)].groupby("mouse_gene")["zebrafish_gene"]
    gene_info["zebrafish_genes"] = copies.agg(lambda genes: ";".join(sorted(genes))).reindex(shared_genes)
    gene_info["n_zebrafish_copies"] = copies.size().reindex(shared_genes)

    # 4. convert and save every study
    rows = []
    for accession in accessions:
        adata = ad.read_h5ad(preprocess_data.REPOSITORY / index.loc[accession, "path"])
        if species_by_study[accession] == "zebrafish":
            counts = to_mouse_genes(adata, gene_table, shared_genes)
        else:
            counts = adata[:, shared_genes].layers["counts"]
        result = make_matched_study(adata, counts, gene_info)
        file_name = Path(index.loc[accession, "path"]).name
        result.write_h5ad(output_folder / file_name, compression="gzip")
        rows.append(dict(accession=accession, species=species_by_study[accession],
                         path=f"data/matched/{file_name}", n_cells=result.n_obs, n_genes=result.n_vars,
                         n_genes_before=adata.n_vars))
        print(f"{accession}: {adata.n_vars} -> {result.n_vars} genes")

    # 5. tables
    gene_table.to_csv(output_folder / "gene_table.csv", index=False)
    gene_table[gene_table["match_type"].isin(["no_match", "ambiguous"])].to_csv(output_folder / "zebrafish_only_genes.csv",
                                                                            index=False)
    pd.DataFrame(rows).to_csv(output_folder / "index.csv", index=False)
    counts_by_type = gene_table["match_type"].value_counts().to_dict()
    (output_folder / "summary.json").write_text(json.dumps(dict(n_shared_genes=len(shared_genes),
                                                    zebrafish_genes_by_match_type=counts_by_type), indent=1))
    print(f"{len(shared_genes)} shared genes; zebrafish genes by match type: {counts_by_type}")
    print("Saved to", output_folder)
    return gene_table


def load(accession):
    """Read one gene-matched study back."""
    path = next(OUTPUT_FOLDER.glob(f"[!.]*_{accession}.h5ad"))   # [!.] skips macOS "._" copies
    return ad.read_h5ad(path)
