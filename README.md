# Heal Yeah

How similar are the injury responses of matching cell types in mouse and zebrafish? We compared PCA, probabilistic PCA, scVI, scGen, DisCoVR and conformal autoencoders across six single-cell RNA sequencing studies covering 128,824 cells from 43 samples.

## Final submission

- [Final poster (PDF)](Documents/STAT%204243%20Poster%20Final.pptx.pdf)
- [Datasets and preprocessing](Documents/Datasets_and_preprocessing.md)
- [PCA methods](Documents/PCA_methods.md)
- [DisCoVR methods](Documents/DisCoVR_methods.md)
- [TranscriptFormer discussion](Documents/TranscriptFormer_discussion.md)

## Explore the results

The [species separation scores](src/outputs/latent_comparison_all_cells/species_separation.csv), [factor analysis](src/outputs/latent_comparison_all_cells/factor_analysis.csv) and [saved embeddings](src/outputs/latent_comparison_all_cells/latents/) cover all 128,824 cells. You can inspect the tables directly on GitHub. The [report tables](src/figures/) and [analysis scripts](src/tests/) support the figures. Generated images and notebook outputs are excluded.

## Run the group analysis

From the repository root, run `python -m pip install -r requirements.txt`. Open the notebooks in Jupyter or VS Code using that Python environment. Run each notebook from `src/` in a separate kernel. See the [analysis guide](src/README.md) for details about each step.

1. [Prepare the studies and fit scCODA](src/run_pipeline.ipynb). On a fresh checkout, set `RUN_STEP_0 = True` before running the notebook to download the public data and build the count matrices. Leave `REBUILD = False` to reuse existing files.
2. [Analyze injury responses and gene programs](src/run_steps_5_to_7_all_cells.ipynb).
3. [Check scCODA stability](src/run_sccoda_stability.ipynb).
4. [Validate on tendon data](src/run_tendon_validation.ipynb) only if you have the Huang lab counts in `data/Huang Lab scRNA-seq/VA001-008 counts/`. These data are excluded from the repository.

To reproduce the full model comparison, run [the latent comparison notebook](src/tests/test_latent_comparison.ipynb) from `src/tests/` with `ALL_CELLS = True`. The default uses a sample.

## Poster analysis and additional notebooks

The poster scripts use a separate input layout and fit PCA, scGen and DisCoVR. Run these scripts from the repository root.

1. [Regenerate coordinates](src/regenerate_coordinates.py) prepares the expression matrix and fits the three models.
2. [Regenerate poster figures](src/regenerate_poster_figures.py) draws figures 4–7 from the saved models and coordinates.
3. [Disentanglement metrics](src/disentanglement_metrics.ipynb) evaluates species mixing and transfer across species using the coordinates from step 1.

```sh
python src/regenerate_coordinates.py
python src/regenerate_poster_figures.py
```

The submission includes cell annotations, gene lists and sample titles. Raw counts and the poster pipeline’s cached models are excluded. Place the extracted GEO counts in `data/GSE135985/`, `data/GSE145980/`, `data/GSE153480/`, `data/GSE155678/` and `data/GSE306419/`. Save [GSE137971_RAW.tar](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE137nnn/GSE137971/suppl/GSE137971_RAW.tar) in `data/final_report/`. The scripts download missing ZFIN and Hallmark references and cache results in `data/`.

The separate [TranscriptFormer versus PCA notebook](src/transcriptformer_vs_pca.ipynb) uses the mouse digit study and requires precomputed embeddings in `data/embeddings.h5ad`.
