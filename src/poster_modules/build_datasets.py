import re
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy import io, sparse


def read_mtx(files):
    names = {file: file.name.lower() for file in files if not file.name.startswith("._")}
    matrix = next(file for file, name in names.items() if re.search(r"matrix\.mtx(\.gz)?$", name))
    barcodes = next(file for file, name in names.items() if "barcodes" in name)
    features = next(file for file, name in names.items() if re.search(r"(features|genes)\.tsv(\.gz)?$", name))

    genes = pd.read_csv(features, sep="\t", header=None, dtype=str)
    cells = pd.read_csv(barcodes, sep="\t", header=None, dtype=str)[0].values
    counts = sparse.csr_matrix(io.mmread(matrix)).T.tocsr()
    gene_info = pd.DataFrame({"gene_ids": genes[0].values}, index=pd.Index(genes[1].values, dtype=str))
    adata = ad.AnnData(X=counts.astype(np.float32), obs=pd.DataFrame(index=pd.Index(cells, dtype=str)), var=gene_info)
    if genes.shape[1] > 2:
        adata = adata[:, (genes[2] == "Gene Expression").values].copy()
    adata.var_names_make_unique()
    return adata


def read_10x_h5(files):
    adata = sc.read_10x_h5(next(file for file in files if file.name.endswith(".h5")), gex_only=True)
    adata.var_names_make_unique()
    return adata
