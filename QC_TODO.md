# Remaining QC checks

Basic numeric filters are applied. Next, review the plots for sample effects and quality-related patterns.

- **GSE135985:** review mitochondrial-only exclusions; clarify the doublet rule.
- **GSE143888 / GSE142366 RNA:** identify doublets (two cells measured together). Recheck GSE142366's upper gene cutoff afterward.
- **GSE145980:** identify residual heart-muscle cells and doublets; review high-mitochondrial cells.
- **GSE153480 RNA:** identify the red-blood-cell group excluded by the authors.
- **GSE153479 / GSE261907 ATAC:** obtain TSS enrichment scores and resolve multiplet/high-count groups. GSE261907 also lacks ATAC mitochondrial percentages.
- **GSE155678:** resolve the RNA filtering workflow and obtain original ATAC QC information.
- **GSE142365 / GSE215986:** obtain original QC or cell-identity confidence information.

GSE306419's documented numeric QC is complete. Before time-point comparisons, resolve the conflicting GSE145980 records and missing GSE215986 sample assignments.

Some checks require author data. See [QC_RECOMMENDATIONS.md](QC_RECOMMENDATIONS.md) for details.
