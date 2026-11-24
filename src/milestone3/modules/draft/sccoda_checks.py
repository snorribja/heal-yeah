"""DRAFT step 8: how stable are the pooled scCODA results (step 4)?

Not part of run_pipeline.ipynb yet; used by run_pipeline_draft.ipynb. Results go to outputs/draft/sccoda_checks/.
The main results in outputs/cell_type_growth/ are only read, never changed.

Refits the pooled model (scCODA.fit_pooled) with
    - other sampler seeds (same studies), and
    - one study left out at a time,
and checks, for every confident pooled change of step 4, whether each refit finds it again: confident, same direction.

Usage:
    import sccoda_checks
    stability = sccoda_checks.run()
"""
import time

import numpy as np
import pandas as pd

import preprocess_data
import scCODA

# ---------------- settings ----------------
SEEDS = [1, 2]                  # seed 0 is the main run
NUM_SAMPLES = 5000              # fewer samples than the main run (10,000) to keep the checks quicker
NUM_WARMUP = 500
LEAVE_ONE_STUDY_OUT = True
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "draft" / "sccoda_checks"
KEEP = ["comparison", "cell_type", "sccoda_log2_change", "lower_89", "upper_89", "confident"]


def main_results():
    folder = scCODA.OUTPUT_FOLDER / "pooled"
    return pd.concat([pd.read_csv(folder / "pooled_conditions.csv"), pd.read_csv(folder / "pooled_differences.csv")],
                     ignore_index=True)


def refit(accessions, seed, label):
    old = scCODA.SEED, scCODA.NUM_SAMPLES, scCODA.NUM_WARMUP
    scCODA.SEED, scCODA.NUM_SAMPLES, scCODA.NUM_WARMUP = seed, NUM_SAMPLES, NUM_WARMUP
    try:
        start = time.time()
        pooled = scCODA.fit_pooled(accessions)
        print(f"{label}: done in {(time.time() - start) / 60:.0f} min")
    except Exception as error:          # one failed refit should not stop the others
        print(f"{label}: FAILED ({error})")
        return pd.DataFrame(columns=KEEP + ["run"])
    finally:
        scCODA.SEED, scCODA.NUM_SAMPLES, scCODA.NUM_WARMUP = old
    table = pd.concat([pooled["conditions"], pooled["differences"]], ignore_index=True)[KEEP]
    return table.assign(run=label)


def run(accessions=preprocess_data.ACCESSIONS):
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in SEEDS:
        runs.append(refit(accessions, seed, f"seed {seed}"))
        pd.concat(runs).to_csv(OUTPUT_FOLDER / "refits.csv", index=False)       # saved after every refit
    if LEAVE_ONE_STUDY_OUT:
        for left_out in accessions:
            runs.append(refit([accession for accession in accessions if accession != left_out], 0, f"without {left_out}"))
            pd.concat(runs).to_csv(OUTPUT_FOLDER / "refits.csv", index=False)
    refits = pd.concat(runs, ignore_index=True)

    main = main_results()
    main = main[main["confident"] == True][KEEP]
    rows = []
    for _, change in main.iterrows():
        same = refits[(refits["comparison"] == change["comparison"]) & (refits["cell_type"] == change["cell_type"])]
        found = same[(same["confident"] == True)
                     & (np.sign(same["sccoda_log2_change"]) == np.sign(change["sccoda_log2_change"]))]
        missing = sorted(set(refits["run"]) - set(found["run"]))
        rows.append(dict(comparison=change["comparison"], cell_type=change["cell_type"],
                         main_log2_change=change["sccoda_log2_change"], main_lower_89=change["lower_89"],
                         main_upper_89=change["upper_89"], refits=refits["run"].nunique(),
                         found_again=found["run"].nunique(), not_found_in="; ".join(missing)))
    stability = pd.DataFrame(rows)
    stability.to_csv(OUTPUT_FOLDER / "stability.csv", index=False)
    print("Saved to", OUTPUT_FOLDER)
    return stability
