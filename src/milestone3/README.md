# Milestone 3

Final project code for the zebrafish vs mouse regeneration scRNA-seq analysis
(heart, fin/digit tip, skin; all cell types).

`run_pipeline.ipynb` runs the steps in order and checks each one. It reads data from `data/` at the repo root (not tracked by Git).
`data/` holds only the datasets and reference gene tables; analysis results go to `outputs/` in this folder.

## Folders

- `run_pipeline.ipynb`: the driver notebook.
- `modules/`: the `.py` files with the code for each step.
- `tests/`: one test notebook per analysis module, plus `test_data.py`.
- `outputs/`: analysis results.

## Steps

0. Build the datasets (only needed once; off by default in the notebook).
   `download_data.py` downloads each study's GEO metadata and count files (never raw reads) into
   `data/<species>_<tissue>_<GSE>/` and writes the sample lists in `data/manifests/`.
   `build_datasets.py` turns each download into one raw-count `.h5ad` with the same layout for every
   study, in `data/raw_counts/` (plus `index.csv`). Downloading uses `GEOparse`.
1. `preprocess_data.py`: sample design, QC (min genes, max mitochondrial %, Scrublet
   doublets) and log-normalisation for the studies in `ACCESSIONS` (6 for now; Johnson digit tip GSE143888 is left out). Reads `data/raw_counts/`, writes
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
   Figures: `plot_heatmaps()` (Milestone 2 Figure 2) and `plot_presence()`.

## Analysis modules (being tested)

Each is tested in its own notebook before it is added to `run_pipeline.ipynb`: `test_pca.ipynb`, `test_scGen.ipynb` and
`test_discover.ipynb`. They read the labels from step 3, so run `test_label_cell_types.ipynb` (or step 3) first;
`test_label_cell_types.ipynb` and `test_scCODA.ipynb` are kept for quick checks of steps 3 and 4.
They are in `tests/`, and `test_data.py` there holds the loading code they share.

- `pca.py`: PCA and probabilistic PCA (closed form, PyTorch).
- `scGen.py`: scGen VAE in PyTorch (scgen package defaults), plus the injury shift and scGen's prediction.
- `discover.py`: Discover (DisCoVR) VAE in PyTorch, with species as the condition: shared part z and
  species-specific part w.

Every model has `fit(adata)`, `embed(adata)` and `decode(latent)`.
