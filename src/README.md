# Final project

We compare injury responses in mouse and zebrafish using single-cell RNA sequencing data from heart, fin or digit tip, and skin.
This folder contains the group analysis, saved embeddings and result tables. Figure scripts regenerate plots locally.
Run the pipeline notebooks from `src/`. Run files in `tests/` from `src/tests/`.
The two additional notebooks for the poster and TranscriptFormer have separate inputs described in the [repository guide](../README.md).
Datasets live under `data/` at the repository root. Results go to `outputs/`.

## Folders

- `run_pipeline.ipynb`: steps 0-4 (build datasets, preprocess, match genes, label cell types, scCODA).
- `run_steps_5_to_7_all_cells.ipynb`: steps 5-7 on all 128,824 cells (injury response in PCA, scGen and DisCoVR;
  gene programs; zebrafish-only genes).
- `run_sccoda_stability.ipynb`: step 8, how stable scCODA is.
- `run_tendon_validation.ipynb`: the held-out Huang lab tendon data.
- `modules/`: the `.py` files with the code for each step. `modules/draft/` holds the step 5-8 and tendon modules
  for the all-cell analysis and validation.
- `tests/`: model comparison notebooks and `make_*.py` scripts that draw the report figures.
- `outputs/`: results (see below).
- `figures/`: report tables and a guide to generating figures (see `figures/README.md`).

The poster scripts use `poster_modules/` and `inputs/` to reproduce the earlier three-model analysis. The group pipeline uses `modules/`.

## Saved embeddings and model weights

The [full model comparison](outputs/latent_comparison_all_cells/) includes species separation scores, factor analysis and UMAP coordinates. The [embeddings](outputs/latent_comparison_all_cells/latents/) follow the row order in `cell_names.npy`. They cover pPCA, scVI, scGen, and the shared and condition-specific representations of DisCoVR and the conformal autoencoder.

Use the saved embeddings for downstream analysis. To regenerate them for all 128,824 cells, run [the comparison notebook](tests/test_latent_comparison.ipynb) from `src/tests/` with `ALL_CELLS = True`. The [scGen and DisCoVR weights](outputs/refit_with_weights/) come from a separate refit.

## Outputs

The following paths are relative to `src/outputs/`.

- `cell_types/`: step 3 labels. `cell_type_growth/`: step 4 scCODA (per study, pooled, full posterior).
- `draft_full/`: steps 5-7 on all cells. `draft/sccoda_checks/`: step 8. `draft/tendon/`: tendon validation.
- `integration/`: Harmony, scVI and scGen batch removal vs DisCoVR z (iLISI, cLISI, species accuracy).
- `factor_model/`: how much of each latent space is species, tissue, study, cell type, phase or outcome.
- `latent_comparison_all_cells/`: the final models (above).
- `report_figures/`: source tables and the output location for generated plots.

- `draft/injury_response/`, `draft/gene_programs/`, `draft/summary/`, `model_comparison/`: the earlier run capped at
  1,000 cells per sample. Kept only because some figure scripts (`make_activation_figures.py`, `make_pca_figures.py`,
  `make_gene_set_figures.py`, `make_summary_figures.py`, `make_report_figures.py`, `make_latent_umaps.py`) read them.
  The final numbers are the all-cells ones in `draft_full/`.

## Steps

0. Build the datasets (only needed once; off by default in the notebook).
   `download_data.py` downloads each study's GEO metadata and count files (never raw reads) into
   `data/<species>_<tissue>_<GSE>/` and writes the sample lists in `data/manifests/`.
   `build_datasets.py` turns each download into one raw-count `.h5ad` with the same layout for every
   study, in `data/raw_counts/` (plus `index.csv`). Downloading uses `GEOparse`.
1. `preprocess_data.py`: sample design, QC (min genes, max mitochondrial %, Scrublet
   doublets) and log-normalisation for the studies in `ACCESSIONS` (six studies, excluding Johnson digit tip GSE143888). Reads `data/raw_counts/`, writes
   `data/preprocessed/` (per-study `.h5ad`, `index.csv`, `design.csv`, and cells removed at each
   step in `qc_per_sample.csv`, `qc_per_group.csv`, `qc_per_dataset.csv`).
   Results are saved with the settings used and reloaded when nothing changed.
   Doublet calling uses Scrublet in scanpy, which needs `scikit-image`.
2. `match_genes.py`: puts every study on the same mouse genes using ZFIN orthologs
   (zebrafish copies of one mouse gene are added together). Writes `data/matched/` plus
   `gene_table.csv` and `zebrafish_only_genes.csv`. Needs
   `data/reference/zfin_mouse_orthologs.txt` (downloaded from ZFIN if missing).
3. `label_cell_types.py`: one shared list of 19 cell types. Mouse markers from PanglaoDB + CellMarker 2.0
   (via the clustermole package); zebrafish markers from the adult Zebrafish Cell Landscape (Jiang et al. 2021),
   Supplementary Table 2 (Data Sheet 2), saved as `data/reference/zebrafish_cell_landscape_markers.xlsx`. Without
   that file, the ZFIN orthologs of the mouse markers are used. Leiden clusters per study are labelled by their best marker
   score; unmatched clusters get species-only labels. A cross-species check on one-to-one orthologs is saved as a
   figure. Writes `outputs/cell_types/`. Needs `pyreadr`, `openpyxl` and `leidenalg`.
4. `scCODA.py`: which cell types grow. Counts cells per sample and cell type (from `outputs/cell_types/<GSE>.csv`)
   and fits scCODA per study with two reference cell types; a change is confident only if both fits agree and its 89% interval leaves out 0 (each fit's sampler acceptance rate is saved). The raw
   change in percentage is the simpler check. `run_pooled()` also fits all studies together, one change per condition
   (zebrafish regenerating, mouse regenerating, mouse scarring) with 89% intervals, the scarring minus regenerating
   difference (pooled and within each study), and a table of every study next to the pooled answer. Writes
   `outputs/cell_type_growth/`. Needs `pertpy[jax]`.
   Figures: `plot_heatmaps()` and `plot_presence()`.

5-7. `run_steps_5_to_7_all_cells.ipynb` (modules `draft/injury_response.py`, `draft/gene_programs.py`,
   `draft/zebrafish_only_genes.py`, using `pca.py`, `scGen.py` and `discover.py`).
8. `run_sccoda_stability.ipynb` (module `draft/sccoda_checks.py`).

## Latent model modules

- `pca.py`: PCA and probabilistic PCA (closed form, PyTorch).
- `scGen.py`: scGen VAE in PyTorch, plus the injury shift and scGen's prediction.
- `discover.py`: DisCoVR VAE in PyTorch, with species as the condition: shared part z and species part w.
- `conformal_autoencoder.py`: autoencoder with a shared part z and species part w whose encoder gradients are kept
  orthogonal.
- `integration.py`, `factor_model.py`, `latent_comparison.py`: compare the latent spaces.
- `gene_drivers.py`: which genes drive each latent direction.

See `tests/` for the model comparison notebooks and analysis scripts.
