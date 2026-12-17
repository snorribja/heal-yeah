"""Is the local species signal in z about species or about the study? Each study is one species. Run from src/final/tests/.
Share of each cell's 20 nearest neighbours that are its own species, within shared cell types: (a) neighbours from other
samples, (b) neighbours from other STUDIES only. For every cell the candidates are drawn to hold equally many cells of both
species, so 0.5 = mixed in both. Writes outputs/disentanglement/species_or_study.csv (one row per model and cell type)."""
import sys
sys.path.append("../modules")
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import preprocess_data
FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells"
names = np.load(FOLDER / "latents" / "cell_names.npy", allow_pickle=True).astype(str)
obs = pd.read_csv(FOLDER / "umap_coordinates.csv", index_col=0, usecols=[0, 1, 2, 3, 4, 5]).loc[names].reset_index(drop=True)
obs["sample"] = [n.split("_")[0] for n in names]
print(pd.crosstab(obs["study"], [obs["species"], obs["tissue"]]))
rng = np.random.default_rng(0)
TYPES = ["endothelial", "fibroblast", "macrophage", "mural", "neutrophil", "suprabasal_keratinocyte", "t_nk_cell"]
rows = []
for model in ["scGen", "scVI", "DisCoVR z", "conformal AE z", "DisCoVR w"]:
    x = np.load(FOLDER / "latents" / f"{model}.npy").astype(float)
    for cell_type in TYPES:
        cells = obs[obs["cell_type"] == cell_type]
        row = dict(model=model, cell_type=cell_type)
        for kind in ["sample", "study"]:
            scores = {}
            for unit, own in cells.groupby(kind):
                rest = cells[cells[kind] != unit]
                own_species = own["species"].iloc[0]
                same, other = rest[rest["species"] == own_species], rest[rest["species"] != own_species]
                size = min(len(same), len(other), 1500)
                if size < 50 or len(own) < 20:
                    continue
                queries = rng.choice(own.index, min(len(own), 300), replace=False)
                pool = np.concatenate([rng.choice(same.index, size, replace=False), rng.choice(other.index, size, replace=False)])
                _, near = NearestNeighbors(n_neighbors=20).fit(x[pool]).kneighbors(x[queries])
                scores.setdefault(own_species, []).append((near < size).mean())
            row[f"other_{kind}"] = np.mean([np.mean(v) for v in scores.values()]) if len(scores) == 2 else np.nan
        rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(preprocess_data.RESULTS_FOLDER / "disentanglement" / "species_or_study.csv", index=False)
print(table.groupby("model", sort=False)[["other_sample", "other_study"]].agg(["mean", "min", "max", "count"]).round(2).to_string())
print(table.pivot(index="cell_type", columns="model", values="other_study").round(2).to_string())
