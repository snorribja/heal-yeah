"""Explicitness and DCI disentanglement averaged over 20 random splits by sample. Run from src/final/tests/.

One split can mislead: species in conformal AE z ranges from near chance to 0.94 depending on which samples are held
out. Same cells and classifier as disentanglement_metrics.run. Splits where a factor has one value in the test samples
are skipped for that factor. Writes outputs/disentanglement/explicitness_splits.csv and dci_splits.csv.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
sys.path.append("../modules")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import preprocess_data
import disentanglement_metrics as metrics

FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "disentanglement"
MODELS = ["pPCA", "scVI", "scGen", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]
SPLITS = 20


def load():
    names = np.load(FOLDER / "latents" / "cell_names.npy", allow_pickle=True).astype(str)
    cells = pd.read_csv(FOLDER / "umap_coordinates.csv", index_col=0, usecols=[0, 1, 2, 3, 4, 5]).loc[names]
    cells["sample"] = [name.split("_")[0] for name in names]
    design = pd.read_csv(preprocess_data.OUTPUT_FOLDER / "design.csv").set_index("sample")
    cells["phase"] = cells["sample"].map(design["phase"])
    chosen = metrics.draw_cells(metrics.CELLS_FOR_DCI, len(cells))
    return cells.iloc[chosen].reset_index(drop=True), chosen


def one(job):
    model, seed = job
    cells, chosen = load()
    latent = np.load(FOLDER / "latents" / f"{model}.npy").astype(np.float64)[chosen]
    rows, columns = [], []
    for factor in metrics.FACTORS:
        labels, groups = cells[factor].astype(str).to_numpy(), cells["sample"].to_numpy()
        _, test = next(metrics.GroupShuffleSplit(n_splits=1, test_size=metrics.TEST_FRACTION, random_state=seed)
                       .split(latent, labels, groups))
        if len(set(labels[test])) < 2:
            continue
        importance, accuracy, explicitness = metrics.fit_factor(latent, labels, groups, seed)
        columns.append(importance)
        rows.append(dict(model=model, split=seed, factor=factor, explicitness=explicitness, balanced_accuracy=accuracy))
    score = np.nan
    if len(columns) == len(metrics.FACTORS):
        score = metrics.dci_scores(np.column_stack(columns), {factor: 0 for factor in metrics.FACTORS})["disentanglement"][0]
    return rows, dict(model=model, split=seed, disentanglement=score)


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as pool:
        results = list(pool.map(one, [(model, seed) for model in MODELS for seed in range(SPLITS)]))
    explicitness = pd.DataFrame([row for rows, _ in results for row in rows])
    dci = pd.DataFrame([row for _, row in results])
    explicitness.to_csv(OUTPUT_FOLDER / "explicitness_splits.csv", index=False)
    dci.to_csv(OUTPUT_FOLDER / "dci_splits.csv", index=False)
    print(explicitness.groupby(["model", "factor"], sort=False)["explicitness"].agg(["mean", "std", "min", "max", "count"]).round(2).to_string())
    print(dci.groupby("model", sort=False)["disentanglement"].agg(["mean", "std", "count"]).round(3).to_string())
