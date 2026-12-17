"""MIC (Reshef et al. 2011) between the z and w dimensions of DisCoVR and the conformal AE. Run from src/final/tests/.

Low values mean z and w carry separate information. Uses several random draws of cells, because MIC is slow on all
cells, and compares with the value after shuffling the cells of w (what independent blocks give at this sample size).
Writes outputs/disentanglement/mic.csv (one row per model and draw) and mic_<model>.csv (mean dimension table).
"""
import sys
import time
sys.path.append("../modules")
import numpy as np
import pandas as pd
import preprocess_data
import maximal_information
from disentanglement_metrics import BLOCK_PAIRS, draw_cells

LATENT_FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "latents"
OUTPUT_FOLDER = preprocess_data.RESULTS_FOLDER / "disentanglement"
CELLS, DRAWS = 2000, 5


def check():
    """Known answers: noiseless relationships give 1, independent variables give a low value."""
    generator = np.random.default_rng(0)
    x, noise = generator.random(CELLS), generator.random(CELLS)
    values = dict(line=maximal_information.mic(x, 2 * x), parabola=maximal_information.mic(x, (x - 0.5) ** 2),
                  sine=maximal_information.mic(x, np.sin(4 * np.pi * x)), independent=maximal_information.mic(x, noise))
    print("check", {name: round(value, 3) for name, value in values.items()}, flush=True)
    assert min(values["line"], values["parabola"], values["sine"]) > 0.95 and values["independent"] < 0.2


def run():
    check()
    rows = []
    for model, (z_name, w_name) in BLOCK_PAIRS.items():
        z, w = [np.load(LATENT_FOLDER / f"{name}.npy").astype(np.float64) for name in (z_name, w_name)]
        tables = []
        for draw in range(DRAWS):
            start = time.time()
            chosen = draw_cells(CELLS, len(z), seed=draw)
            table, shuffled = maximal_information.block_dependence(z[chosen], w[chosen], seed=draw)
            tables.append(table)
            rows.append(dict(model=model, draw=draw, cells=CELLS, z_dimensions=z.shape[1], w_dimensions=w.shape[1],
                             mean_mic=table.mean(), mean_mic_shuffled=shuffled.mean(),
                             strongest_mic=table.max(), strongest_mic_shuffled=shuffled.max(),
                             best_per_z_dimension=table.max(axis=1).mean(),
                             best_per_z_dimension_shuffled=shuffled.max(axis=1).mean()))
            print(model, draw, f"{time.time() - start:.0f} s", flush=True)
        pd.DataFrame(np.mean(tables, axis=0), index=[f"z{i}" for i in range(z.shape[1])],
                     columns=[f"w{i}" for i in range(w.shape[1])]).to_csv(OUTPUT_FOLDER / f"mic_{model.replace(' ', '_')}.csv")
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_FOLDER / "mic.csv", index=False)
    print(result.groupby("model").agg(["mean", "std"]).T.round(3).to_string())


if __name__ == "__main__":
    run()
