"""Gene matching groups figure for the report: how zebrafish and mouse genes fall into the match types of step 2.
Run from src/milestone3/tests/ after step 2. The figure goes to outputs/report_figures/gene_matching_groups.png."""
import sys
sys.path.append("../modules")
import pandas as pd
import anndata as ad
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import preprocess_data
import match_genes

output_folder = preprocess_data.RESULTS_FOLDER / "report_figures"
output_folder.mkdir(parents=True, exist_ok=True)

# zebrafish side: one row per zebrafish gene in gene_table.csv
gene_table = pd.read_csv(match_genes.OUTPUT_FOLDER / "gene_table.csv")
zebrafish_counts = gene_table["match_type"].value_counts()

# mouse side: every gene measured in at least one mouse study, grouped by how it is matched
design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv")
mouse_studies = design[(design["species"] == "mouse") & design["accession"].isin(preprocess_data.ACCESSIONS)]
mouse_genes = set()
for path in preprocess_data.OUTPUT_FOLDER.glob("mouse_*.h5ad"):
    if path.stem.split("_")[-1] in set(mouse_studies["accession"]):
        mouse_genes |= set(ad.read_h5ad(path, backed="r").var_names)


def mouse_genes_of(match_type):
    genes = gene_table.loc[gene_table["match_type"] == match_type, "mouse_gene"].dropna()
    return set(genes.str.split(";").explode())


one_to_one = mouse_genes_of("one_to_one") & mouse_genes
receives_copies = mouse_genes_of("copies_combined") & mouse_genes
ambiguous_only = (mouse_genes_of("ambiguous") & mouse_genes) - one_to_one - receives_copies
no_match = mouse_genes - one_to_one - receives_copies - ambiguous_only

panels = [
    (f"Zebrafish genes (total {len(gene_table):,})",
     [("One-to-one", zebrafish_counts.get("one_to_one", 0)),
      ("2+ zebrafish \u2192 1 mouse", zebrafish_counts.get("copies_combined", 0)),
      ("1 zebrafish \u2192 2+ mouse", zebrafish_counts.get("ambiguous", 0)),
      ("Zebrafish-specific", zebrafish_counts.get("no_match", 0))]),
    (f"Mouse genes (total {len(mouse_genes):,})",
     [("One-to-one", len(one_to_one)),
      ("2+ zebrafish \u2192 1 mouse", len(receives_copies)),
      ("1 zebrafish \u2192 2+ mouse", len(ambiguous_only)),
      ("Mouse-specific", len(no_match))]),
]
colors = ["#2b7bba", "#5fb3a0", "#d9a441", "#bbbbbb"]

figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(wspace=0.75))
for axis, (title, bars) in zip(axes, panels):
    labels = [label for label, _ in bars]
    values = [value for _, value in bars]
    axis.barh(range(len(bars)), values, color=colors)
    for row, value in enumerate(values):
        axis.text(value + max(values) * 0.01, row, f"{value:,}", va="center", fontsize=10)
    axis.set_yticks(range(len(bars)), labels, fontsize=10.5)
    axis.invert_yaxis()
    axis.set_xlim(0, max(values) * 1.2)
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axis.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    axis.set_xlabel("number of genes")
    axis.set_title(title)
    axis.spines[["top", "right"]].set_visible(False)
figure.savefig(output_folder / "gene_matching_groups.png", dpi=200, bbox_inches="tight")
print("zebrafish:", dict(zebrafish_counts))
print("mouse:", len(mouse_genes), "one-to-one", len(one_to_one), "receives copies", len(receives_copies),
      "ambiguous only", len(ambiguous_only), "no match", len(no_match))
