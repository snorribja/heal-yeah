"""Do MIG(w;z) and MIC(w;z) depend on the number of nearest neighbours? Run from src/final/tests/.
Same as run_block_mic.py with k from 20 to 1000. The same cells are used for every k: all cells for species; for cell type
only types with more than 400 cells in the draw (k up to 200). Writes outputs/disentanglement/block_mic_neighbours.csv."""
import numpy as np
import pandas as pd
import run_block_mic as block
from disentanglement_metrics import BLOCK_PAIRS, draw_cells, entropy

names = np.load(block.LATENT_FOLDER / "cell_names.npy", allow_pickle=True).astype(str)
cells = pd.read_csv(block.LATENT_FOLDER.parent / "umap_coordinates.csv", index_col=0, usecols=[0, 1, 2, 3, 4, 5]).loc[names]
rows = []
for model, (z_name, w_name) in BLOCK_PAIRS.items():
    z, w = [np.load(block.LATENT_FOLDER / f"{name}.npy").astype(np.float64) for name in (z_name, w_name)]
    for draw in range(3):
        chosen = draw_cells(block.CELLS, len(z), seed=draw)
        for factor, sizes in [("species", [20, 50, 100, 200, 500, 1000]), ("cell_type", [20, 50, 100, 200])]:
            labels = cells[factor].astype(str).to_numpy()[chosen]
            kept = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy() > 400
            total = entropy(labels[kept])
            for neighbours in sizes:
                block.NEIGHBOURS = neighbours
                in_z, in_w = [block.information_with_label(part[chosen][kept], labels[kept]) for part in (z, w)]
                rows.append(dict(model=model, factor=factor, neighbours=neighbours, draw=draw, share_in_z=in_z / total,
                                 share_in_w=in_w / total, mig=(in_w - in_z) / total, mic=in_w / (in_w + in_z)))
table = pd.DataFrame(rows)
table.to_csv(block.OUTPUT_FOLDER / "block_mic_neighbours.csv", index=False)
print(table.groupby(["factor", "model", "neighbours"], sort=False)[["share_in_z", "share_in_w", "mig", "mic"]].mean().round(2).to_string())
