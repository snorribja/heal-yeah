"""Label the cell types of every study with one shared list of cell types.

1. Marker panels, one per species, for the same cell-type names (CELL_TYPES below):
   * mouse: genes listed by both PanglaoDB (Franzen et al. 2019) and CellMarker 2.0 (Hu et al. 2023, mouse,
     normal tissue), as bundled in the clustermole package. A gene also listed for 2 or more of our other
     types is dropped; the rest are ranked by the number of CellMarker studies and the top 8 are kept.
   * zebrafish: the Zebrafish Cell Landscape (Jiang et al. 2021), an atlas of adult zebrafish tissues. Its
     Supplementary Table 2 lists the marker genes of every cluster in every tissue (saved as
     data/reference/zebrafish_cell_landscape_markers.xlsx). ATLAS_CLUSTERS below says which atlas clusters
     belong to each of our types; a gene is ranked by how many of those clusters list it, then by fold change.
     The atlas has no dendritic, epicardial, Schwann or blastema cluster, so zebrafish cells of those kinds
     get species-only labels. If the atlas file is missing, the ZFIN zebrafish orthologs of the mouse markers
     are used instead (all copies, e.g. col1a1a and col1a1b).
2. Each study is clustered on its own (Leiden). Every cluster gets the type whose markers score highest,
   if that score is at least MIN_SCORE and at least MIN_MARGIN above the runner-up. A cluster that
   matches no type gets a species-only label, e.g. "zebrafish_only_12".
3. Cross-species check: for every type, the average expression of the one-to-one orthologs is compared
   between zebrafish and mouse. Each zebrafish type should be most similar to the mouse type with the same name.

Writes outputs/cell_types/:
    <GSE>.csv                       one row per cell: sample, cluster, cell_type, subtype (cell type + cluster)
    <GSE>_cluster_scores.csv        marker score of every cluster for every type, and the label it got
    <GSE>_type_means.csv            average expression of every gene in every cell type (for the check)
    figures/<GSE>_markers.png       marker dot plot per cluster
    figures/<GSE>_umap.png          UMAP coloured by cell type and sample
    cross_species_check.csv / .png  correlation of every zebrafish type with every mouse type
and the marker panels in data/reference/markers/.

Usage:
    import label_cell_types
    label_cell_types.run()
"""
import re
import urllib.request

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

import preprocess_data
import match_genes

# ---------------- settings ----------------
# our cell type: (PanglaoDB cell types, CellMarker cell types as a regular expression)
CELL_TYPES = {
    "fibroblast":              (["Fibroblasts"], r"^fibroblast$"),
    "endothelial":             (["Endothelial cells"], r"^endothelial cell$"),
    "lymphatic_endothelial":   ([], r"^lymphatic endothelial cell$"),
    "mural":                   (["Pericytes", "Smooth muscle cells", "Vascular smooth muscle cells"],
                                r"^(pericyte|smooth muscle cell|vascular smooth muscle cell)$"),
    "macrophage":              (["Macrophages", "Monocytes"], r"^(macrophage|monocyte)$"),
    "neutrophil":              (["Neutrophils"], r"^neutrophil$"),
    "dendritic_cell":          (["Dendritic cells"], r"^(dendritic cell|conventional dendritic cell)$"),
    "t_nk_cell":               (["T cells", "NK cells"], r"^(t cell|natural killer cell)$"),
    "b_cell":                  (["B cells"], r"^b cell$"),
    "basal_keratinocyte":      (["Basal cells"], r"^(basal cell|basal keratinocyte)$"),
    "suprabasal_keratinocyte": (["Keratinocytes"], r"^(suprabasal cell|keratinocyte)$"),
    "osteo_chondro":           (["Osteoblasts", "Osteocytes", "Chondrocytes"], r"^(osteoblast|osteocyte|chondrocyte)$"),
    "cardiomyocyte":           (["Cardiomyocytes"], r"^cardiomyocyte$"),
    "epicardial":              (["Mesothelial cells"], r"^(epicardial cell|mesothelial cell)$"),
    "schwann_neural":          (["Schwann cells"], r"^schwann cell$"),
    "pigment":                 (["Melanocytes"], r"^melanocyte$"),
    "erythroid":               (["Erythroblasts", "Erythroid-like and erythroid precursor cells", "Reticulocytes"],
                                r"^(erythrocyte|erythroblast|erythroid cell|red blood cell)$"),
    "platelet_thrombocyte":    (["Platelets", "Megakaryocytes"], r"^(platelet|megakaryocyte)$"),
    "blastema_progenitor":     ([], r"^(mesenchymal progenitor cell|mesenchymal stem cell)$"),
}

# Zebrafish Cell Landscape clusters that belong to each of our types, as (sheet, cluster number, atlas name).
# Only clusters whose top genes agree with their name are used. For example the skin cluster named
# "Fibroblast" has sperm and cilia genes on top, so the skin "Stromal cell" cluster is used instead.
ATLAS_CLUSTERS = {
    "fibroblast":              [("Heart", 5, "Fibroblast (Matrix)"), ("Skin", 7, "Stromal cell"),
                                ("Caudal Fin", 4, "Stromal cell"), ("Swim bladder", 7, "Stromal cell_rbp4 high")],
    "endothelial":             [("Heart", 10, "Endocardial cell"), ("Kidney", 17, "Vascular endothelial cell")],
    "lymphatic_endothelial":   [("Brain", 20, "Meningeal mural lymphatic endothelial cell")],
    "mural":                   [("Heart", 2, "Smooth muscle cell")],
    "macrophage":              [("Heart", 3, "Macrophage"), ("Skin", 9, "Macrophage"), ("Caudal Fin", 15, "Macrophage"),
                                ("Blood", 4, "Macrophage"), ("Kidney", 2, "Macrophage"), ("Spleen", 3, "Macrophage")],
    "neutrophil":              [("Heart", 7, "Granulocyte"), ("Skin", 11, "Granulocyte"), ("Caudal Fin", 17, "Granulocyte"),
                                ("Blood", 2, "Granulocyte"), ("Kidney", 3, "Granulocyte"), ("Spleen", 2, "Granulocyte")],
    "t_nk_cell":               [("Heart", 6, "T cell"), ("Brain", 5, "T cell"), ("Caudal Fin", 13, "Lymphoid cell"),
                                ("Swim bladder", 8, "Lymphoid cell"), ("Spleen", 13, "NK-like cell")],
    "b_cell":                  [("Blood", 6, "B cell"), ("Spleen", 7, "B cell")],
    "basal_keratinocyte":      [("Skin", 3, "Epidermal cell"), ("Caudal Fin", 1, "Epithelial cell")],
    "suprabasal_keratinocyte": [("Skin", 6, "Keratinocyte"), ("Caudal Fin", 8, "Keratinocyte")],
    "osteo_chondro":           [("Skin", 13, "Stromal cell_scpp7 high"), ("Caudal Fin", 19, "Stromal cell_prg4a high")],
    "cardiomyocyte":           [("Heart", 4, "Cardiomyocyte"), ("Heart", 11, "Cardiomyocyte_nppb high")],
    "pigment":                 [("Swim bladder", 14, "Pigment cell")],
    "erythroid":               [("Blood", 3, "Erythrocyte"), ("Heart", 9, "Erythrocyte"), ("Kidney", 6, "Erythrocyte"),
                                ("Spleen", 11, "Erythrocyte_cahz high")],
    "platelet_thrombocyte":    [("Blood", 1, "Thrombocyte")],
}
TOP_GENES_PER_CLUSTER = 50     # genes taken from each atlas cluster (largest fold change, adjusted p < 0.05)
MAX_ATLAS_CELL_TYPES = 8       # a gene in the top genes of more atlas cell types than this is too common to be a marker
MAX_MARKERS = 8                # markers kept per type
MIN_MARKERS = 4                # if fewer pass the rule, the best single-database genes are added
MIN_MARKERS_PRESENT = 2        # a type needs this many of its markers in a study to be scored there
LEIDEN_RESOLUTION = 1.0
MIN_SCORE = 0.1                # a cluster's best marker score must be at least this
MIN_MARGIN = 0.05              # ... and at least this much higher than the second best
MANUAL_LABELS = {}             # fix a cluster by hand, e.g. {"GSE153480": {"7": "epicardial"}}
SEED = 0

CLUSTERMOLE_URL = "https://raw.githubusercontent.com/igordot/clustermole/master/R/sysdata.rda"
MARKER_FOLDER = preprocess_data.REPOSITORY / "data" / "reference" / "markers"
ATLAS_FILE = preprocess_data.REPOSITORY / "data" / "reference" / "zebrafish_cell_landscape_markers.xlsx"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "cell_types"


# ---------------- marker panels ----------------
def read_marker_databases():
    """PanglaoDB and CellMarker mouse markers from the clustermole package (downloaded once)."""
    import pyreadr
    MARKER_FOLDER.mkdir(parents=True, exist_ok=True)
    file = MARKER_FOLDER / "clustermole_sysdata.rda"
    if not file.exists():
        urllib.request.urlretrieve(CLUSTERMOLE_URL, file)
    table = pyreadr.read_r(str(file))["clustermole_markers_tbl"]
    panglaodb = table[(table["db"] == "PanglaoDB") & (table["species"] == "MM")]
    cellmarker = table[(table["db"] == "CellMarker") & (table["species"] == "MM")].copy()
    cellmarker["pmid"] = cellmarker["celltype"].str.extract(r"PMID:(\d+)")[0]
    cellmarker = cellmarker[~cellmarker["celltype"].str.contains(r"\(")]      # "(disease)" = not normal tissue
    cellmarker["name"] = (cellmarker["celltype"].str.replace(r"\[PMID:\d+\]", "", regex=True)
                          .str.strip().str.lower())
    return panglaodb, cellmarker


def build_mouse_panel():
    panglaodb, cellmarker = read_marker_databases()
    rows = []
    for cell_type, (panglaodb_names, cellmarker_pattern) in CELL_TYPES.items():
        in_panglaodb = set(panglaodb.loc[panglaodb["celltype"].isin(panglaodb_names), "gene_mm"])
        matches = cellmarker[cellmarker["name"].str.match(cellmarker_pattern)]
        studies = matches.groupby("gene_mm")["pmid"].nunique()
        pmids = matches.dropna(subset=["pmid"]).groupby("gene_mm")["pmid"].agg(lambda s: ";".join(sorted(set(s))))
        for gene in in_panglaodb | set(studies.index):
            rows.append(dict(cell_type=cell_type, gene=gene, panglaodb=gene in in_panglaodb,
                             cellmarker_studies=int(studies.get(gene, 0)), cellmarker_pmids=pmids.get(gene, "")))
    evidence = pd.DataFrame(rows)
    evidence["other_types"] = evidence["gene"].map(evidence.groupby("gene")["cell_type"].nunique()) - 1
    evidence["both_databases"] = evidence["panglaodb"] & (evidence["cellmarker_studies"] > 0)
    evidence = evidence.sort_values(["cell_type", "both_databases", "cellmarker_studies", "gene"],
                                    ascending=[True, False, False, True])

    panel = []
    for cell_type in CELL_TYPES:
        candidates = evidence[(evidence["cell_type"] == cell_type) & (evidence["other_types"] <= 1)]
        chosen = candidates[candidates["both_databases"]].head(MAX_MARKERS).assign(source="PanglaoDB+CellMarker")
        if len(chosen) < MIN_MARKERS:
            extra = (candidates[~candidates["both_databases"]]
                     .sort_values(["cellmarker_studies", "panglaodb"], ascending=False)
                     .head(MIN_MARKERS - len(chosen)))
            extra = extra.assign(source=np.where(extra["cellmarker_studies"] > 0, "CellMarker only", "PanglaoDB only"))
            chosen = pd.concat([chosen, extra])
        panel.append(chosen)
    panel = pd.concat(panel)[["cell_type", "gene", "source", "cellmarker_studies", "cellmarker_pmids"]]
    MARKER_FOLDER.mkdir(parents=True, exist_ok=True)
    evidence.to_csv(MARKER_FOLDER / "mouse_marker_evidence.csv", index=False)
    panel.to_csv(MARKER_FOLDER / "mouse_markers.csv", index=False)
    return panel


def is_named_gene(gene):
    """False for ribosomal, mitochondrial and unnamed genes, and for gene names Excel turned into dates."""
    if not isinstance(gene, str):
        return False
    return not re.match(r"^(rp[ls]|RPL|mt-|si:|zgc:|wu:|im:|LOC|CABZ|CR\d|CT\d|CU\d|BX\d|AL\d|FO\d|FP\d|FQ\d|LO\d|NC-)", gene)


def read_atlas():
    """Top marker genes of every cluster in every adult tissue of the Zebrafish Cell Landscape."""
    sheets = pd.read_excel(ATLAS_FILE, sheet_name=None)
    tables = []
    for sheet, table in sheets.items():
        if "cluster" not in table.columns or "hpf" in sheet:          # skip the embryo sheets and the barcode sheet
            continue
        # the "cell type" column lists the name of cluster 1, 2, 3, ... from the top of the sheet down
        cell_type_column = [column for column in table.columns if "cell type" in str(column)][0]
        names = table[cell_type_column].dropna().astype(str).str.strip().tolist()
        table = table[(table["p_val_adj"] < 0.05) & (table["avg_logFC"] > 0) & table["gene"].map(is_named_gene)]
        table = table.sort_values("avg_logFC", ascending=False).groupby("cluster").head(TOP_GENES_PER_CLUSTER)
        table = table.assign(sheet=sheet, atlas_name=table["cluster"].map(lambda number: names[number - 1]))
        tables.append(table[["sheet", "cluster", "atlas_name", "gene", "avg_logFC"]])
    return pd.concat(tables, ignore_index=True)


def build_zebrafish_panel_from_atlas():
    atlas = read_atlas()
    # in how many atlas cell types a gene is a top gene ("Macrophage" and "Macrophage_marco high" count once)
    atlas["base_name"] = atlas["atlas_name"].str.split("_").str[0]
    cell_types_per_gene = atlas.groupby("gene")["base_name"].nunique()

    rows = []
    for cell_type, clusters in ATLAS_CLUSTERS.items():
        for sheet, cluster_number, atlas_name in clusters:
            genes = atlas[(atlas["sheet"] == sheet) & (atlas["cluster"] == cluster_number)]
            assert (genes["atlas_name"] == atlas_name).all(), f"{sheet} cluster {cluster_number} is not {atlas_name}"
            for _, gene in genes.iterrows():
                rows.append(dict(cell_type=cell_type, gene=gene["gene"], fold_change=gene["avg_logFC"],
                                 atlas_cluster=f"{sheet} {atlas_name}"))
    evidence = pd.DataFrame(rows)
    evidence = (evidence.groupby(["cell_type", "gene"])
                .agg(clusters=("atlas_cluster", "nunique"), mean_fold_change=("fold_change", "mean"),
                     source=("atlas_cluster", lambda s: "Zebrafish Cell Landscape: " + "; ".join(sorted(set(s)))))
                .reset_index())
    evidence["other_types"] = evidence["gene"].map(evidence.groupby("gene")["cell_type"].nunique()) - 1
    evidence["atlas_cell_types"] = evidence["gene"].map(cell_types_per_gene)
    evidence = evidence.sort_values(["cell_type", "clusters", "mean_fold_change"], ascending=[True, False, False])
    evidence.to_csv(MARKER_FOLDER / "zebrafish_marker_evidence.csv", index=False)

    panel = []
    for cell_type in ATLAS_CLUSTERS:
        candidates = evidence[(evidence["cell_type"] == cell_type) & (evidence["other_types"] <= 1)
                              & (evidence["atlas_cell_types"] <= MAX_ATLAS_CELL_TYPES)]
        panel.append(candidates.head(MAX_MARKERS)[["cell_type", "gene", "source"]])
    return pd.concat(panel, ignore_index=True)


def build_zebrafish_panel(mouse_panel):
    MARKER_FOLDER.mkdir(parents=True, exist_ok=True)
    if ATLAS_FILE.exists():
        panel = build_zebrafish_panel_from_atlas()
        print("zebrafish markers from the Zebrafish Cell Landscape")
    else:
        orthologs = match_genes.read_zfin_table()
        rows = []
        for _, marker in mouse_panel.iterrows():
            for zebrafish_gene in sorted(set(orthologs.loc[orthologs["mouse_gene"] == marker["gene"], "zebrafish_gene"])):
                rows.append(dict(cell_type=marker["cell_type"], gene=zebrafish_gene,
                                 source=f"ZFIN ortholog of mouse {marker['gene']}"))
        panel = pd.DataFrame(rows)
        print(f"zebrafish markers: ZFIN orthologs of the mouse markers ({ATLAS_FILE.name} not found)")
    panel.to_csv(MARKER_FOLDER / "zebrafish_markers.csv", index=False)
    return panel


def marker_panels():
    mouse = build_mouse_panel()
    return {"mouse": mouse, "zebrafish": build_zebrafish_panel(mouse)}


# ---------------- one study ----------------
def cluster(adata):
    """Leiden clusters and a UMAP of one study (on a copy, so adata keeps all genes)."""
    work = adata.copy()
    sc.pp.highly_variable_genes(work, n_top_genes=3000)
    work = work[:, work.var["highly_variable"]].copy()
    sc.pp.scale(work, max_value=10)
    sc.tl.pca(work, n_comps=30, random_state=SEED)
    sc.pp.neighbors(work, n_neighbors=15, transformer="sklearn", random_state=SEED)
    sc.tl.leiden(work, resolution=LEIDEN_RESOLUTION, flavor="leidenalg", random_state=SEED, key_added="cluster")
    sc.tl.umap(work, random_state=SEED)
    adata.obs["cluster"] = work.obs["cluster"].astype(str).values
    adata.obsm["X_umap"] = work.obsm["X_umap"]


def score_clusters(adata, panel):
    """Average marker score of every cluster for every type that has enough markers in this study."""
    scores = {}
    for cell_type, markers in panel.groupby("cell_type", sort=False):
        present = [gene for gene in markers["gene"].unique() if gene in adata.var_names]
        if len(present) >= MIN_MARKERS_PRESENT:
            sc.tl.score_genes(adata, present, score_name="score", random_state=SEED)
            scores[cell_type] = adata.obs["score"].values
    adata.obs.drop(columns="score", inplace=True, errors="ignore")
    return pd.DataFrame(scores, index=adata.obs_names).groupby(adata.obs["cluster"].values).mean()


def assign_labels(cluster_scores, species, accession):
    labels = {}
    for cluster_name, scores in cluster_scores.iterrows():
        ranked = scores.sort_values(ascending=False)
        if ranked.iloc[0] >= MIN_SCORE and ranked.iloc[0] - ranked.iloc[1] >= MIN_MARGIN:
            labels[cluster_name] = ranked.index[0]
        else:
            labels[cluster_name] = f"{species}_only_{cluster_name}"
    labels.update(MANUAL_LABELS.get(accession, {}))
    return labels


def label_study(accession, panels):
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    (OUTPUT_FOLDER / "figures").mkdir(exist_ok=True)
    adata = preprocess_data.load(accession)
    species = adata.obs["species"].iloc[0]
    panel = panels[species]

    cluster(adata)
    cluster_scores = score_clusters(adata, panel)
    labels = assign_labels(cluster_scores, species, accession)
    adata.obs["cell_type"] = adata.obs["cluster"].map(labels)
    adata.obs["subtype"] = adata.obs["cell_type"] + "_" + adata.obs["cluster"]

    adata.obs[["sample", "cluster", "cell_type", "subtype"]].to_csv(OUTPUT_FOLDER / f"{accession}.csv")
    cluster_scores.assign(label=pd.Series(labels)).rename_axis("cluster").to_csv(
        OUTPUT_FOLDER / f"{accession}_cluster_scores.csv")
    type_means = pd.DataFrame(
        {cell_type: np.asarray(adata[adata.obs["cell_type"] == cell_type].X.mean(axis=0)).ravel()
         for cell_type in adata.obs["cell_type"].unique()}, index=adata.var_names)
    type_means.to_csv(OUTPUT_FOLDER / f"{accession}_type_means.csv")

    # figures
    shown = {cell_type: [gene for gene in markers["gene"] if gene in adata.var_names][:4]
             for cell_type, markers in panel.groupby("cell_type", sort=False)}
    shown = {cell_type: genes for cell_type, genes in shown.items() if genes}
    adata.obs["cluster_label"] = (adata.obs["cluster"] + " " + adata.obs["cell_type"]).astype("category")
    sc.pl.dotplot(adata, shown, groupby="cluster_label", show=False, return_fig=True).savefig(
        OUTPUT_FOLDER / "figures" / f"{accession}_markers.png", dpi=120, bbox_inches="tight")
    figure = sc.pl.umap(adata, color=["cell_type", "sample"], ncols=2, wspace=0.6, show=False, return_fig=True)
    figure.suptitle(accession)
    figure.savefig(OUTPUT_FOLDER / "figures" / f"{accession}_umap.png", dpi=110, bbox_inches="tight")
    plt.close("all")

    counts = adata.obs["cell_type"].value_counts()
    print(f"{accession}: {adata.obs['cluster'].nunique()} clusters -> {counts.to_dict()}")
    return counts


# ---------------- cross-species check ----------------
def cross_species_check(accessions):
    """Correlate every zebrafish type with every mouse type on one-to-one orthologs.

    For each species, the type means of its studies are averaged, and every gene is centred across that
    species' types (so the comparison is about which genes mark a type, not overall expression levels).
    """
    gene_table = pd.read_csv(match_genes.OUTPUT_FOLDER / "gene_table.csv")
    one_to_one = gene_table[gene_table["match_type"] == "one_to_one"][["zebrafish_gene", "mouse_gene"]]

    means = {"zebrafish": [], "mouse": []}
    for accession in accessions:
        species = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").query("accession == @accession")["species"].iloc[0]
        type_means = pd.read_csv(OUTPUT_FOLDER / f"{accession}_type_means.csv", index_col=0)
        type_means = type_means[[t for t in type_means.columns if t in CELL_TYPES]]
        means[species].append(type_means)
    if not means["zebrafish"] or not means["mouse"]:
        print("cross-species check needs at least one study of each species")
        return None

    def species_profile(tables, gene_column):
        combined = pd.concat(tables, axis=1)
        combined = combined.T.groupby(level=0).mean().T                  # average a type over studies
        combined = combined.reindex(one_to_one[gene_column]).set_axis(one_to_one["mouse_gene"].values)
        combined = combined.dropna()
        return combined.sub(combined.mean(axis=1), axis=0)                # centre each gene across types

    zebrafish = species_profile(means["zebrafish"], "zebrafish_gene")
    mouse = species_profile(means["mouse"], "mouse_gene")
    genes = zebrafish.index.intersection(mouse.index)
    correlation = pd.DataFrame({mouse_type: [np.corrcoef(zebrafish.loc[genes, zebrafish_type],
                                                         mouse.loc[genes, mouse_type])[0, 1]
                                             for zebrafish_type in zebrafish.columns]
                                for mouse_type in mouse.columns}, index=zebrafish.columns)
    correlation.index.name = "zebrafish_type"
    best = correlation.idxmax(axis=1)
    summary = pd.DataFrame({"best_mouse_match": best, "correlation": correlation.max(axis=1),
                            "same_name_correlation": [correlation.loc[t, t] if t in correlation.columns else np.nan
                                                      for t in correlation.index]})
    summary["passes"] = summary["best_mouse_match"] == summary.index
    correlation.to_csv(OUTPUT_FOLDER / "cross_species_correlation.csv")
    summary.to_csv(OUTPUT_FOLDER / "cross_species_check.csv")

    figure, axis = plt.subplots(figsize=(0.5 * len(correlation.columns) + 3, 0.45 * len(correlation) + 2))
    image = axis.imshow(correlation.values, cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
    axis.set_yticks(range(len(correlation.index)), correlation.index)
    for row, zebrafish_type in enumerate(correlation.index):
        column = list(correlation.columns).index(best[zebrafish_type])
        axis.text(column, row, "*", ha="center", va="center")
    axis.set_xlabel("mouse cell type")
    axis.set_ylabel("zebrafish cell type")
    axis.set_title(f"Cross-species ortholog correlation on {len(genes)} one-to-one orthologs")
    figure.colorbar(image, ax=axis, label="correlation")
    figure.savefig(OUTPUT_FOLDER / "cross_species_ortholog_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"cross-species check: {summary['passes'].sum()} of {len(summary)} zebrafish types match the mouse type "
          f"with the same name")
    return summary


# ---------------- all studies ----------------
def run(accessions=preprocess_data.ACCESSIONS):
    panels = marker_panels()
    for species, panel in panels.items():
        print(f"{species} markers: {panel.groupby('cell_type').size().to_dict()}")
    counts = {accession: label_study(accession, panels) for accession in accessions}
    table = pd.DataFrame(counts).fillna(0).astype(int)
    table.to_csv(OUTPUT_FOLDER / "cells_per_type.csv")
    check = cross_species_check(accessions)
    print("Saved to", OUTPUT_FOLDER)
    return table, check


def load(accession):
    return pd.read_csv(OUTPUT_FOLDER / f"{accession}.csv", index_col=0)
