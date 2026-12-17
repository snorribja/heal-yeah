"""Do the block metrics miss a split that is visible in the UMAPs? Run from src/final/tests/. Writes
outputs/disentanglement/metric_checks.csv. For each block: share of variance explained by species / cell type / tissue / study;
species information (20 neighbours) overall, after removing what cell type and tissue already give, and after shuffling
species; same-species share among neighbours from OTHER samples, within shared cell types; same on the 2-D UMAP."""
import sys
sys.path.append("../modules")
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import preprocess_data
from run_block_mic import information_with_label
from disentanglement_metrics import draw_cells, entropy
FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells"
names = np.load(FOLDER / "latents" / "cell_names.npy", allow_pickle=True).astype(str)
full = pd.read_csv(FOLDER / "umap_coordinates.csv", index_col=0).loc[names]
print(list(full.columns))
full["sample"] = [n.split("_")[0] for n in names]
chosen = draw_cells(20000, len(full), seed=3)
obs = full.iloc[chosen].reset_index(drop=True)
species = obs["species"].astype(str).to_numpy()
print(pd.crosstab(obs["tissue"], obs["species"])); print(pd.crosstab(obs["cell_type"], obs["species"]))

def explained(x, labels):
    x = x - x.mean(0); total = (x ** 2).sum(); means = pd.DataFrame(x).groupby(np.asarray(labels)).transform("mean").to_numpy()
    return (means ** 2).sum() / total

def mixing(x, mask):
    """Species balanced same-species share of neighbours from other samples, 0.5 = mixed."""
    rows = np.flatnonzero(mask); s = species[rows]; smp = obs["sample"].to_numpy()[rows]
    smallest = min((s == v).sum() for v in np.unique(s))
    keep = np.sort(np.concatenate([np.random.default_rng(0).choice(np.flatnonzero(s == v), smallest, replace=False) for v in np.unique(s)]))
    y, sm, block = s[keep], smp[keep], x[rows][keep]
    _, idx = NearestNeighbors(n_neighbors=min(400, len(keep) - 1)).fit(block).kneighbors(block)
    out = []
    for i, r in enumerate(idx):
        r = r[sm[r] != sm[i]][:20]
        if len(r) == 20: out.append((y[r] == y[i]).mean())
    return np.mean(out) if out else np.nan

counts = pd.crosstab(obs["cell_type"], obs["species"])
shared = [c for c in counts.index if counts.loc[c].min() >= 100 and c != "unassigned"]
print("shared types", shared)
rows = []
for model in ["scGen", "scVI", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]:
    x = np.load(FOLDER / "latents" / f"{model}.npy").astype(float)[chosen]
    row = dict(model=model, **{f"variance_{f}": explained(x, obs[f].astype(str)) for f in ["species", "cell_type", "tissue", "study"]})
    row["species_information_share"] = information_with_label(x, species) / entropy(species)
    row["shuffled_within_all"] = information_with_label(x, np.random.default_rng(0).permutation(species)) / entropy(species)
    info = tot = 0
    for c in shared:
        m = (obs["cell_type"] == c).to_numpy()
        info += m.sum() * information_with_label(x[m], species[m]); tot += m.sum() * entropy(species[m])
    row["species_information_within_cell_type"] = info / tot
    row["same_species_neighbours"] = np.nanmean([mixing(x, (obs["cell_type"] == c).to_numpy()) for c in shared])
    rows.append(row)
table = pd.DataFrame(rows); table.to_csv(preprocess_data.RESULTS_FOLDER / "disentanglement" / "metric_checks.csv", index=False)
print(table.round(3).T.to_string())
