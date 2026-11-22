# Milestone 3

Final project code for the zebrafish vs mouse regeneration scRNA-seq analysis
(heart, fin/digit tip, skin; all cell types).

`run_pipeline.ipynb` runs the steps in order and checks each one. It reads data from `data/` at the repo root (not tracked by Git).

## Steps

0. Build the datasets (only needed once; off by default in the notebook).
   `download_data.py` downloads each study's GEO metadata and count files (never raw reads) into
   `data/<species>_<tissue>_<GSE>/` and writes the sample lists in `data/manifests/`.
   `build_datasets.py` turns each download into one raw-count `.h5ad` with the same layout for every
   study, in `data/raw_counts/` (plus `index.csv`). Downloading uses `GEOparse`.
1. `preprocess_data.py`: sample design, QC (min genes, max mitochondrial %, Scrublet
   doublets) and log-normalisation for the 7 studies. Reads `data/raw_counts/`, writes
   `data/preprocessed/` (per-study `.h5ad`, `index.csv`, `design.csv`, and cells removed at each
   step in `qc_per_sample.csv`, `qc_per_group.csv`, `qc_per_dataset.csv`).
   Results are saved with the settings used and reloaded when nothing changed.
   Doublet calling uses Scrublet in scanpy, which needs `scikit-image`.
2. `match_genes.py`: puts every study on the same mouse genes using ZFIN orthologs
   (zebrafish copies of one mouse gene are added together). Writes `data/matched/` plus
   `gene_table.csv` and `zebrafish_only_genes.csv`. Needs
   `data/reference/zfin_mouse_orthologs.txt` (downloaded from ZFIN if missing).
