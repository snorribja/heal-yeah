"""Refit scGen and DisCoVR on all cells and save their weights, for the gene program results (decoders are needed).

Same data, genes, settings and seed as the final models (test_latent_comparison.ipynb with ALL_CELLS = True):
every cell of every sample, 2,000 matched genes, seed 0. Everything is written to a NEW folder,
outputs/refit_with_weights/; the final latents in outputs/latent_comparison_all_cells/latents/ and anything in
backups/ are only read, never written. A model whose weight file is already in the new folder is skipped, so an
interrupted run can simply be started again.

At the end the refit latents are compared with the final latents (correlation per dimension, and whether the
activation values agree), so we know how close the refit decoders are to the final models.

Run from src/final/tests/ (about 1 to 1.5 hours on the Mac):
    python refit_gene_program_models.py
Reload with scGen.ScGen.load(folder / "scGen.pt") and discover.Discover.load(folder / "DisCoVR.pt").
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.append("../modules")
import preprocess_data
import test_data
import scGen
import discover

SEED = 0
NUMBER_OF_GENES = 2000
FINAL_LATENT_FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "latents"
REFIT_FOLDER = preprocess_data.RESULTS_FOLDER / "refit_with_weights"
REFIT_LATENT_FOLDER = REFIT_FOLDER / "latents"


def save_new(file_path, values):
    """np.save, but never over an existing file."""
    if file_path.exists():
        raise FileExistsError(f"{file_path} already exists; not overwriting it")
    np.save(file_path, values)


def compare_with_final(model_name, refit_latent, cells):
    """How close is the refit latent to the final one? Latent axes can come out rotated or flipped, so we compare
    the activation values (which do not depend on rotation) and the best matching correlation per dimension."""
    final_latent = np.load(FINAL_LATENT_FOLDER / f"{model_name}.npy")
    correlations = np.corrcoef(final_latent.T, refit_latent.T)[:final_latent.shape[1], final_latent.shape[1]:]
    best_match = np.abs(correlations).max(axis=1)
    final_activation = scGen.activation_table(final_latent, cells)["activation"]
    refit_activation = scGen.activation_table(refit_latent, cells)["activation"]
    return dict(model=model_name, identical=bool(np.allclose(final_latent, refit_latent, atol=1e-4)),
                median_best_dimension_correlation=float(np.median(best_match)),
                activation_spearman=float(spearmanr(final_activation, refit_activation)[0]),
                number_of_groups=len(final_activation))


def run():
    start = time.time()
    REFIT_LATENT_FOLDER.mkdir(parents=True, exist_ok=True)
    studies = test_data.load_studies(preprocess_data.ACCESSIONS, 10**9, SEED)
    both_species = test_data.both_species(studies, NUMBER_OF_GENES)
    final_cell_names = np.load(FINAL_LATENT_FOLDER / "cell_names.npy", allow_pickle=True)
    assert (final_cell_names == both_species.obs_names.to_numpy()).all(), "cells differ from the final models"
    if not (REFIT_LATENT_FOLDER / "cell_names.npy").exists():
        np.save(REFIT_LATENT_FOLDER / "cell_names.npy", both_species.obs_names.to_numpy())

    if not (REFIT_FOLDER / "DisCoVR.pt").exists():
        print("fitting DisCoVR", flush=True)
        model = discover.Discover().fit(both_species, seed=SEED)
        model.save(REFIT_FOLDER / "DisCoVR.pt")
        shared, specific = model.encode_all(both_species)
        save_new(REFIT_LATENT_FOLDER / "DisCoVR z.npy", np.asarray(shared))
        save_new(REFIT_LATENT_FOLDER / "DisCoVR w.npy", np.asarray(specific))
        print(f"DisCoVR saved ({(time.time() - start) / 60:.0f} min)", flush=True)

    if not (REFIT_FOLDER / "scGen.pt").exists():
        print("fitting scGen", flush=True)
        model = scGen.ScGen().fit(both_species, seed=SEED)
        model.save(REFIT_FOLDER / "scGen.pt")
        save_new(REFIT_LATENT_FOLDER / "scGen.npy", np.asarray(model.embed(both_species)))
        print(f"scGen saved ({(time.time() - start) / 60:.0f} min)", flush=True)

    # cell labels for the comparison, with group, outcome and phase from the design table
    cells = both_species.obs.copy()
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").set_index("sample")
    for column in ["group", "outcome", "phase"]:
        cells[column] = cells["sample"].astype(str).map(design[column])
    cells["injured"] = cells["injured"].astype(bool)
    comparison = pd.DataFrame([compare_with_final(name, np.load(REFIT_LATENT_FOLDER / f"{name}.npy"), cells)
                               for name in ["DisCoVR z", "DisCoVR w", "scGen"]])
    comparison.to_csv(REFIT_FOLDER / "refit_vs_final_latents.csv", index=False)
    print(comparison.round(3).to_string())
    print(f"TOTAL MINUTES {(time.time() - start) / 60:.0f}")


if __name__ == "__main__":
    run()
