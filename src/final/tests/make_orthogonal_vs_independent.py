"""Schematic: why orthogonal latent coordinates (conformal AE) can still both carry species, and what species-blind
(independent) z looks like. Top row: two-gene toy example. Bottom row: the same check on the final latents.
Run from src/final/tests/. Writes outputs/disentanglement/orthogonal_vs_independent.png."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

OUTPUTS = Path("../outputs")
LATENT_FOLDER = OUTPUTS / "latent_comparison_all_cells" / "latents"
COLORS = {"zebrafish": "#e08a3c", "mouse": "#4a7fb5"}
SEED = 0
CELLS_TO_USE = 30000

figure, axes = plt.subplots(2, 3, figsize=(15, 9.5), gridspec_kw=dict(hspace=0.75, wspace=0.35))
generator = np.random.default_rng(SEED)


def toy_scatter(axis, zebrafish_center, mouse_center, title):
    for species, center in [("zebrafish", zebrafish_center), ("mouse", mouse_center)]:
        points = generator.normal(center, 0.35, size=(300, 2))
        axis.scatter(points[:, 0], points[:, 1], s=6, alpha=0.5, color=COLORS[species], label=species)
    axis.annotate("", xy=(3.6, -0.6), xytext=(-0.6, -0.6), arrowprops=dict(arrowstyle="->", lw=2, color="#2a9d55"))
    axis.annotate("", xy=(-0.6, 3.6), xytext=(-0.6, -0.6), arrowprops=dict(arrowstyle="->", lw=2, color="#8e5ab5"))
    axis.text(3.6, -0.95, "w reads gene a", color="#2a9d55", ha="right", fontsize=8.5)
    axis.text(-0.45, 3.5, "z reads gene b", color="#8e5ab5", fontsize=8.5, va="top")
    axis.text(-0.5, -0.45, "90°", fontsize=8)
    axis.set_xlim(-1, 4)
    axis.set_ylim(-1.2, 4)
    axis.set_xlabel("gene a")
    axis.set_ylabel("gene b")
    axis.set_title(title, fontsize=9.5)
    axis.spines[["top", "right"]].set_visible(False)


toy_scatter(axes[0, 0], (3, 3), (1, 1),
            "A. Orthogonal z and w (conformal AE)\nspecies differ in gene a AND gene b")
toy_scatter(axes[0, 1], (3, 1.8), (1, 1.8),
            "B. Orthogonal AND independent (DisCoVR goal)\nspecies differ only in gene a")

axis = axes[0, 2]
bins = np.linspace(-0.5, 4.5, 40)
# z values in the two toy cases, as stacked histograms
for case, centers, style in [("A: z knows species", {"zebrafish": 3, "mouse": 1}, "-"),
                                                     ("B: z species-blind", {"zebrafish": 1.8, "mouse": 1.8}, "--")]:
    for species, center in centers.items():
        values = generator.normal(center, 0.35, size=3000)
        axis.hist(values, bins=bins, histtype="step", linewidth=1.8, linestyle=style, color=COLORS[species],
                  density=True, label=f"{case}, {species}")
axis.set_xlabel("z value (gene b)")
axis.set_ylabel("density")
axis.set_title("C. What z sees in A vs B\n(the 90° gradients are the same in both)", fontsize=9.5)
axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.5)
axis.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8, markerscale=3)

# real latents: best linear species direction, scored on held-out samples
cell_names = np.load(LATENT_FOLDER / "cell_names.npy", allow_pickle=True).astype(str)
cells = pd.read_csv(OUTPUTS / "latent_comparison_all_cells" / "umap_coordinates.csv", index_col=0,
                    usecols=[0, 1]).loc[cell_names]
species_labels = cells["species"].to_numpy()
samples = np.array([name.split("_")[0] for name in cell_names])
chosen = np.sort(generator.choice(len(cell_names), size=CELLS_TO_USE, replace=False))
split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
train, test = next(split.split(chosen, species_labels[chosen], samples[chosen]))
train, test = chosen[train], chosen[test]

for axis, model in zip(axes[1], ["conformal AE w", "conformal AE z", "DisCoVR z"]):
    latent = np.load(LATENT_FOLDER / f"{model}.npy").astype(np.float64)
    scaler = StandardScaler().fit(latent[train])
    classifier = LogisticRegression(max_iter=2000).fit(scaler.transform(latent[train]), species_labels[train])
    score = classifier.decision_function(scaler.transform(latent[test]))
    score = (score - score.mean()) / score.std()
    bins = np.linspace(-4, 4, 60)
    for species in ["mouse", "zebrafish"]:
        axis.hist(score[species_labels[test] == species], bins=bins, alpha=0.55, density=True,
                  color=COLORS[species], label=species)
    axis.set_title(f"{'DEF'[list(axes[1]).index(axis)]}. {model}: best linear species direction\n"
                   "(held-out samples)", fontsize=9.5)
    axis.set_xlabel("position along species direction (standardised)")
    axis.set_ylabel("density")
    axis.spines[["top", "right"]].set_visible(False)
axes[1, 1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8)
output = OUTPUTS / "disentanglement" / "orthogonal_vs_independent.png"
figure.savefig(output, dpi=200, bbox_inches="tight")
print("saved", output)
