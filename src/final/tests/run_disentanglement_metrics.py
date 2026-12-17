"""Disentanglement metrics (MIG, DCI, modularity, explicitness, block-level z/w) on the final all-cells latents. Run from src/final/tests/.

Reads outputs/latent_comparison_all_cells/latents/ and umap_coordinates.csv (cell labels), and injury phase from
data/preprocessed/design.csv. Writes outputs/disentanglement/{mig,dci,block,modularity,explicitness}.csv. About 2 minutes.
Then run make_disentanglement_figure.py for the figure.
"""
import sys
sys.path.append("../modules")
import numpy as np
import pandas as pd
import preprocess_data
import disentanglement_metrics

LATENT_FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "latents"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "disentanglement"
MODELS = ["pPCA", "scVI", "scGen", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]

cell_names = np.load(LATENT_FOLDER / "cell_names.npy", allow_pickle=True).astype(str)
cells = pd.read_csv(preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "umap_coordinates.csv",
                    index_col=0, usecols=[0, 1, 2, 3, 4, 5]).loc[cell_names]
cells["sample"] = [name.split("_")[0] for name in cells.index]
design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").set_index("sample")
cells["phase"] = cells["sample"].map(design["phase"])

latents = {model: np.load(LATENT_FOLDER / f"{model}.npy").astype(np.float64) for model in MODELS}
results = disentanglement_metrics.run(latents, cells.reset_index(drop=True))
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
for name, table in results.items():
    table.to_csv(OUTPUT_FOLDER / f"{name}.csv", index=False)
    print(name)
    print(table.round(3).to_string())
