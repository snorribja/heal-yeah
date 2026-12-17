"""Gene programs (question 2) from the refit scGen and DisCoVR models (outputs/refit_with_weights/), on all cells.
Run from src/final/tests/ after refit_gene_program_models.py (about 10 minutes).

Same method as modules/draft/gene_programs.py, but with the all-cells models (one scGen for both species, as in
the final models) instead of the November 1,000-cells-per-sample models. For every study, outcome, phase and
cell type (the groups of scGen.activation_table, at least 20 injured and 20 uninjured cells):
    observed          average injured sample minus average uninjured sample, log-normalised expression per gene
    scGen             decode(uninjured cells + injury shift) - decode(uninjured cells)
    DisCoVR           the same with the shift in the shared part z, each cell keeping its own w
    DisCoVR species   what the shift in w adds on top: decode(z + shift z, w + shift w) - decode(z + shift z, w)
Each gene change becomes Hallmark gene set scores (gene_programs.set_scores).

Writes outputs/gene_programs_final_models/:
    set_scores_<source>.csv                one row per group
    set_scores_by_condition_<source>.csv   averaged per cell type and condition
    decoded_vs_observed.csv                Pearson r of decoded vs observed gene changes and set scores, per group
Then make_gene_set_figures.py ../outputs/gene_programs_final_models draws the report figures from these files.
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.append("../modules")
sys.path.append("../modules/draft")
import preprocess_data
import test_data
import scGen
import discover
import gene_programs
from refit_gene_program_models import SEED, NUMBER_OF_GENES, REFIT_FOLDER, REFIT_LATENT_FOLDER

OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "gene_programs_final_models"
SOURCES = ["observed", "scGen", "DisCoVR", "DisCoVR species"]


def decode_in_chunks(decode, *latents, chunk_size=4096):
    """Mean decoded expression over cells, decoded a chunk at a time to save memory."""
    total, number_of_cells = 0.0, len(latents[0])
    for start in range(0, number_of_cells, chunk_size):
        total = total + decode(*[latent[start:start + chunk_size] for latent in latents]).sum(axis=0)
    return total / number_of_cells


def run():
    start = time.time()
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    studies = test_data.load_studies(preprocess_data.ACCESSIONS, 10**9, SEED)
    adata = test_data.both_species(studies, NUMBER_OF_GENES)
    assert (np.load(REFIT_LATENT_FOLDER / "cell_names.npy", allow_pickle=True) == adata.obs_names.to_numpy()).all()
    cells = adata.obs.copy()
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").set_index("sample")
    for column in ["group", "outcome", "phase"]:
        cells[column] = cells["sample"].astype(str).map(design[column])
    cells["injured"] = cells["injured"].astype(bool)

    scgen_model = scGen.ScGen.load(REFIT_FOLDER / "scGen.pt")
    discover_model = discover.Discover.load(REFIT_FOLDER / "DisCoVR.pt")
    scgen_latent = np.load(REFIT_LATENT_FOLDER / "scGen.npy")
    shared = np.load(REFIT_LATENT_FOLDER / "DisCoVR z.npy")
    specific = np.load(REFIT_LATENT_FOLDER / "DisCoVR w.npy")

    def decode_discover(z, w):
        return gene_programs.decode_discover(discover_model, z, w)

    groups = scGen.activation_table(scgen_latent, cells)[["species", "study", "outcome", "phase", "cell_type"]]
    groups = groups.assign(condition=groups["species"] + "_" + groups["outcome"]).reset_index(drop=True)
    changes = {source: [] for source in SOURCES}
    for _, row in groups.iterrows():
        injured, uninjured = gene_programs.group_masks(cells, row["study"], row["outcome"], row["phase"], row["cell_type"])
        both = injured | uninjured
        changes["observed"].append(
            gene_programs.sample_average(gene_programs.dense(adata.X[injured]), cells["sample"][injured])
            - gene_programs.sample_average(gene_programs.dense(adata.X[uninjured]), cells["sample"][uninjured]))
        shift = scGen.injury_shift(scgen_latent[both], cells[both])
        changes["scGen"].append(decode_in_chunks(scgen_model.decode, scgen_latent[uninjured] + shift)
                                - decode_in_chunks(scgen_model.decode, scgen_latent[uninjured]))
        shift_shared = scGen.injury_shift(shared[both], cells[both])
        shift_specific = scGen.injury_shift(specific[both], cells[both])
        before = decode_in_chunks(decode_discover, shared[uninjured], specific[uninjured])
        shared_only = decode_in_chunks(decode_discover, shared[uninjured] + shift_shared, specific[uninjured])
        both_parts = decode_in_chunks(decode_discover, shared[uninjured] + shift_shared, specific[uninjured] + shift_specific)
        changes["DisCoVR"].append(shared_only - before)
        changes["DisCoVR species"].append(both_parts - shared_only)
    changes = {source: np.vstack(values) for source, values in changes.items()}
    print(f"{len(groups)} groups decoded ({(time.time() - start) / 60:.0f} min)", flush=True)

    sets = gene_programs.hallmark_sets()
    genes = list(adata.var_names)
    scores = {}
    for source in SOURCES:
        scores[source] = pd.concat([groups, gene_programs.set_scores(changes[source], genes, sets)], axis=1)
        file_name = source.replace(" ", "_")
        scores[source].to_csv(OUTPUT_FOLDER / f"set_scores_{file_name}.csv", index=False)
        set_names = [column for column in scores[source].columns if column not in groups.columns]
        scores[source].groupby(["cell_type", "condition"])[set_names].mean().to_csv(
            OUTPUT_FOLDER / f"set_scores_by_condition_{file_name}.csv")

    agreement = groups.copy()
    for source in ["scGen", "DisCoVR"]:
        agreement[f"{source}_gene_r"] = [float(np.corrcoef(changes[source][row], changes["observed"][row])[0, 1])
                                         for row in range(len(groups))]
        agreement[f"{source}_set_r"] = [float(np.corrcoef(scores[source].loc[row, set_names].astype(float),
                                                          scores["observed"].loc[row, set_names].astype(float))[0, 1])
                                        for row in range(len(groups))]
    agreement.to_csv(OUTPUT_FOLDER / "decoded_vs_observed.csv", index=False)
    print(agreement[["scGen_gene_r", "DisCoVR_gene_r", "scGen_set_r", "DisCoVR_set_r"]].median().round(2))
    print(f"TOTAL MINUTES {(time.time() - start) / 60:.0f}")


if __name__ == "__main__":
    run()
