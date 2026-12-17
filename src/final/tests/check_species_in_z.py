"""Why do explicitness and block MIC disagree about species in z? Run from src/final/tests/.
Predicts species from each block with a linear and a nearest-neighbour classifier, on held-out samples, over 20 random
splits by sample (explicitness in explicitness.csv uses one split). Writes outputs/disentanglement/species_in_blocks.csv."""
import sys
sys.path.append("../modules")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import preprocess_data
from disentanglement_metrics import draw_cells

FOLDER = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells"
names = np.load(FOLDER / "latents" / "cell_names.npy", allow_pickle=True).astype(str)
cells = pd.read_csv(FOLDER / "umap_coordinates.csv", index_col=0, usecols=[0, 1, 2, 3, 4, 5]).loc[names]
chosen = draw_cells(20000, len(cells), seed=1)
labels = (cells["species"].astype(str).to_numpy()[chosen] == "zebrafish").astype(int)
samples = np.array([name.split("_")[0] for name in names[chosen]])
print("samples", len(set(samples)), "zebrafish share", labels.mean().round(3))
rows = []
for model in ["DisCoVR z", "conformal AE z", "DisCoVR w", "conformal AE w", "scGen", "scVI"]:
    latent = np.load(FOLDER / "latents" / f"{model}.npy").astype(float)[chosen]
    for seed, (train, test) in enumerate(GroupShuffleSplit(20, test_size=0.25, random_state=0).split(latent, labels, samples)):
        if len(set(labels[test])) < 2:
            continue
        scaler = StandardScaler().fit(latent[train])
        for name, classifier in [("linear", LogisticRegression(max_iter=2000)), ("neighbours", KNeighborsClassifier(20))]:
            classifier.fit(scaler.transform(latent[train]), labels[train])
            probability = classifier.predict_proba(scaler.transform(latent[test]))[:, 1]
            rows.append(dict(model=model, classifier=name, split=seed, auc=roc_auc_score(labels[test], probability),
                             balanced_accuracy=balanced_accuracy_score(labels[test], probability > 0.5)))
table = pd.DataFrame(rows)
table.to_csv(preprocess_data.RESULTS_FOLDER / "disentanglement" / "species_in_blocks.csv", index=False)
print(table.groupby(["model", "classifier"], sort=False)[["auc", "balanced_accuracy"]].agg(["median", "min", "max"]).round(2).to_string())
