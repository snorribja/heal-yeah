# Heal Yeah

RNA and ATAC data analysis for regeneration studies.

## Setup

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

Keep the unpacked datasets in `data/`.

## Run

Open the notebook in `src/`, select the `env` Python environment, and run the cells
from top to bottom.

The notebook loads the datasets, applies the available QC filters, and plots
PCA/UMAP for RNA and LSI/UMAP for ATAC. Original counts stay unchanged.

Some QC checks are still missing. See `QC_RECOMMENDATIONS.md` for details.
