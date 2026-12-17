"""Integration scores (iLISI species and study mixing, cLISI cell type purity, silhouette, species from neighbours)
on the final all-cells latents of 2026-12-14. Run from src/final/tests/ (about 10 minutes). Nothing is refit.

Same scores as integration.integration_scores (only cell types found in both species are scored), now on all
128,824 cells instead of the earlier 500-cells-per-sample runs.

Writes outputs/integration_all_cells/:
    integration_scores.csv                 one row per latent space
    integration_scores_per_cell_type.csv   species mixing, study mixing and purity per cell type
    integration_scores.png
"""
import sys
sys.path.append("../modules")
sys.path.append("../modules/draft")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import preprocess_data
import integration
from run_activation_all_cells import LATENT_FOLDER, ALL_MODELS, load_cells

OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "integration_all_cells"


def run():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    summaries, per_cell_types = [], []
    for model_name in ALL_MODELS:
        latent = np.load(LATENT_FOLDER / f"{model_name}.npy")
        summary, per_cell_type = integration.integration_scores(latent, cells)
        summaries.append(dict(model=model_name, **summary))
        per_cell_types.append(per_cell_type.reset_index().assign(model=model_name))
        print(model_name, {name: round(value, 3) for name, value in summary.items()}, flush=True)
    scores = pd.DataFrame(summaries)
    scores.to_csv(OUTPUT_FOLDER / "integration_scores.csv", index=False)
    pd.concat(per_cell_types, ignore_index=True).to_csv(OUTPUT_FOLDER / "integration_scores_per_cell_type.csv", index=False)
    figure = integration.plot_scores(scores)
    figure.suptitle(f"Integration scores on the final latents (all {len(cells):,} cells; cell types in both species)",
                    fontsize=10, y=1.04)
    figure.savefig(OUTPUT_FOLDER / "integration_scores.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    run()
