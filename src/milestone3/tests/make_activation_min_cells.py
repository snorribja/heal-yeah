"""Activation per study, outcome, phase and cell type with a lower cell cutoff (scGen.MIN_CELLS), from the saved
latents of every cell (data/cache/shared_regeneration/, built by make_shared_regeneration_figures.py).
No model is refitted. Run from src/milestone3/tests/ with the huanglab environment.

Writes outputs/draft_full/injury_response_min_cells_<n>/<model>/activation.csv for every cutoff in CUTOFFS
(20 is the original cutoff, kept to check the cache against outputs/draft_full/injury_response/).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path[:0] = ["../modules", "../modules/draft"]
import scGen

CACHE_FOLDER = Path("../../../data/cache/shared_regeneration")
OUTPUT_FOLDER = Path("../outputs/draft_full")
MODELS = ["PCA", "scGen", "Discover"]
CUTOFFS = [20, 5]

latents = dict(np.load(CACHE_FOLDER / "latents.npz"))
cell_info = pd.read_csv(CACHE_FOLDER / "cell_info.csv", index_col=0)
cell_info["injured"] = cell_info["injured"].astype(str).str.lower() == "true"
cell_info = cell_info.reset_index(drop=True)
cell_info["cell_type"] = cell_info["cell_type"].astype(str)

for cutoff in CUTOFFS:
    scGen.MIN_CELLS = cutoff
    for model_name in MODELS:
        table = scGen.activation_table(latents[model_name], cell_info).drop(columns=["shift", "spread"])
        folder = OUTPUT_FOLDER / f"injury_response_min_cells_{cutoff}" / model_name
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / "activation.csv", index=False)
        print(f"cutoff {cutoff}, {model_name}: {len(table)} rows")
