# Final report figures (2026-12-11)

The CSV tables are included. Image names below identify generated plots. Run the corresponding scripts from `src/tests/` to recreate them locally.

## Main text
| File | Section | What it shows |
| --- | --- | --- |
| fig01_model_architectures.png | 3.4 | scCODA, scGen and DisCoVR architectures (simplified stack) |
| fig01b_pipeline_diagram.png/.pdf | 3 | Pipeline flowchart (optional, pick one of fig01/fig01b) |
| fig02_cross_species_ortholog_correlation.png | 4.1 | 10 of 13 zebrafish types match their mouse type |
| fig03_sccoda_pooled.png | 4.2 | The scCODA pooled plot: full posterior of the pooled fit (Normal prior, fibroblast reference), 89% HDI; cell types above the dashed line have an interval that leaves out 0 in at least one arm. Script: tests/make_sccoda_pooled_plot.py |
| fig04_activation_heatmap_full_run.png | 4.3 | Activation per cell type, all 128,824 cells, 3 models |
| fig05_integration_umaps.png | 4.4 | Integration UMAPs by species and cell type |
| fig06_discovr_z_w_pca.png | 4.4 | PCA of DisCoVR z (by cell type) and w (by species) |
| fig05b_integration_scores.png | 4.4 | iLISI, cLISI, silhouette, species kNN for every method (incl. Harmony, study shift) |
| fig07_factor_analysis.png | 4.5 | Factor analysis: variance of PCA, scGen, DisCoVR z and w by species/tissue/study/cell type/phase/outcome |
| table4_factor_analysis.csv | 4.5 | Numbers behind fig07 |
| fig08_zebrafish_vs_mouse_direction.png | 4.6 | Zebrafish vs mouse injury direction, full run (poster Fig. 4) |
| fig09_decoded_vs_observed_gene_sets.png | 4.7 | scGen vs DisCoVR decoding, 37/37 (poster Fig. 6) |
| table2_integration_scores.csv | 4.4 | iLISI / cLISI / species accuracy per method |

## appendix/
A01 gene matching groups, A02 per-study scCODA intervals, A03 scCODA stability,
A04 activation agreement between models,
A06/A07 PCA/UMAP/t-SNE before and after Harmony, A08 PCA after batch correction,
A09 direction cosine by tissue across DisCoVR settings, A10 DisCoVR species-part gene sets (TGF-beta),
A11 zebrafish-only genes, A12 Hallmark gene-set differences.

## alternates/
Other versions to choose from: direction with absolute cosine, activation heatmap with min 20 cells.

## with_ppca_scvi/
Same analyses with five latent spaces (PCA, pPCA, scGen, scVI, DisCoVR z), from the saved integration latents
(21,109 cells, 500 per sample, seed 0; nothing refit). Script: tests/make_ppca_scvi_figures.py.
activation_heatmap_five_models, activation_agreement_five_models (Spearman), integration_scores_five_models,
factor_analysis_five_models (+ CSVs). pPCA activation equals PCA because activation scales each dimension by its spread.
DisCoVR w is not in these latents; it is in fig07.
