import urllib.request
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy import sparse
import preprocess_data

ZFIN_URL = "https://zfin.org/downloads/mouse_orthos.txt"
ZFIN_FILE = preprocess_data.REPOSITORY / "data" / "reference" / "zfin_mouse_orthologs.txt"

def read_zfin_table():
    if not ZFIN_FILE.exists():
        ZFIN_FILE.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", ZFIN_URL)
        urllib.request.urlretrieve(ZFIN_URL, ZFIN_FILE)
    table = pd.read_csv(ZFIN_FILE, sep="\t", header=None, usecols=[1, 3], dtype=str, comment="#")
    table.columns = ["zebrafish_gene", "mouse_gene"]
    return table.dropna().drop_duplicates()


def ortholog_pairs(zebrafish_genes, mouse_genes):
    pairs = read_zfin_table()
    zebrafish_by_lower = {gene.lower(): gene for gene in zebrafish_genes}
    mouse_by_lower = {gene.lower(): gene for gene in mouse_genes}
    pairs["zebrafish_gene"] = pairs["zebrafish_gene"].str.lower().map(zebrafish_by_lower)
    pairs["mouse_gene"] = pairs["mouse_gene"].str.lower().map(mouse_by_lower)
    return pairs.dropna().drop_duplicates()


def make_gene_table(zebrafish_genes, mouse_genes):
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


def to_mouse_genes(adata, gene_table, shared_genes):
    used = gene_table[gene_table["match_type"].isin(["one_to_one", "copies_combined"])
                      & gene_table["mouse_gene"].isin(shared_genes)
                      & gene_table["zebrafish_gene"].isin(adata.var_names)]
    zebrafish_position = pd.Series(range(adata.n_vars), index=adata.var_names)
    mouse_position = pd.Series(range(len(shared_genes)), index=shared_genes)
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
