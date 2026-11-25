"""Report figures made from saved outputs: cross-species correlation heatmap, activation agreement,
decoded vs real changes, and the model comparison. Run from src/milestone3/tests/; figures go to outputs/report_figures/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

outputs = "../outputs"                    # run from src/milestone3/tests/
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
COLORS = {"PCA": "#c8632b", "scGen": "#2f6fbf", "Discover": "#2a9d55"}

# Figure 1: cross-species label check
correlation = pd.read_csv(f"{outputs}/cell_types/cross_species_correlation.csv", index_col=0)
figure, axis = plt.subplots(figsize=(9, 5.6))
image = axis.imshow(correlation.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
axis.set_xticks(range(correlation.shape[1]), [name.replace("_", " ") for name in correlation.columns], rotation=60, ha="right")
axis.set_yticks(range(correlation.shape[0]), [name.replace("_", " ") for name in correlation.index])
axis.set_xlabel("mouse cell type")
axis.set_ylabel("zebrafish cell type")
for row, name in enumerate(correlation.index):
    if name in correlation.columns:
        column = list(correlation.columns).index(name)
        best = correlation.loc[name].idxmax() == name
        axis.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, fill=False,
                                     edgecolor="black", linewidth=2 if best else 1, linestyle="-" if best else "--"))
colorbar = figure.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
colorbar.set_label("correlation")
axis.set_title("Cross-species ortholog correlation", fontsize=11)
figure.tight_layout()
figure.savefig(f"{FIGURE_FOLDER}/cross_species_ortholog_correlation.png", dpi=200, bbox_inches="tight")

# Figure 2: activation agreement between models
activation = pd.read_csv(f"{outputs}/model_comparison/activation_by_model.csv")
pairs = [("scGen", "Discover"), ("scGen", "PCA"), ("Discover", "PCA")]
outcome_colors = {"regenerating": "#2f6fbf", "scarring": "#c8632b"}
figure, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for axis, (first, second) in zip(axes, pairs):
    for outcome, rows in activation.groupby("outcome"):
        axis.scatter(rows[first], rows[second], s=28, color=outcome_colors[outcome], alpha=0.8,
                     edgecolor="white", linewidth=0.6, label=outcome)
    rho = spearmanr(activation[first], activation[second]).statistic
    axis.set_xlabel(f"{first} activation")
    axis.set_ylabel(f"{second} activation")
    axis.set_title(f"{first} vs {second}: Spearman {rho:.2f}", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.25)
handles, labels = axes[0].get_legend_handles_labels()
figure.legend(handles, labels, title="injury outcome", loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
figure.tight_layout()
figure.savefig(f"{FIGURE_FOLDER}/activation_agreement.png", dpi=200, bbox_inches="tight")
print("groups:", len(activation), {f"{a}-{b}": round(spearmanr(activation[a], activation[b]).statistic, 3) for a, b in pairs})

# Figure 4: decoded vs real gene changes
decoded = pd.read_csv(f"{outputs}/draft/gene_programs/decoded_vs_observed.csv")
species_colors = {"zebrafish": "#2a9d55", "mouse": "#7a4fa3"}
figure, axes = plt.subplots(1, 2, figsize=(8.5, 4))
for axis, (level, title) in zip(axes, [("gene", "single genes"), ("set", "Hallmark gene sets")]):
    for species_name, rows in decoded.groupby("species"):
        axis.scatter(rows[f"scGen_{level}_r"], rows[f"Discover_{level}_r"], s=28, alpha=0.8,
                     color=species_colors[species_name], edgecolor="white", linewidth=0.6, label=species_name)
    axis.plot([0, 1], [0, 1], color="#666666", linewidth=1, linestyle="--")
    axis.set_xlim(0, 1.02)
    axis.set_ylim(0, 1.02)
    axis.set_aspect("equal")
    axis.set_xlabel("scGen: r(decoded, real change)")
    axis.set_ylabel("Discover: r(decoded, real change)")
    median_scgen, median_discover = decoded[f"scGen_{level}_r"].median(), decoded[f"Discover_{level}_r"].median()
    axis.set_title(f"{title}\nmedian r: scGen {median_scgen:.2f}, Discover {median_discover:.2f}", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.25)
handles, labels = axes[0].get_legend_handles_labels()
figure.legend(handles, labels, title="species", loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
figure.tight_layout()
figure.savefig(f"{FIGURE_FOLDER}/decoded_vs_real.png", dpi=200, bbox_inches="tight")
print("decoded groups:", len(decoded), "below diagonal (scGen better) genes:", int((decoded.scGen_gene_r > decoded.Discover_gene_r).sum()))

# Figure 5: model comparison (held-out injury prediction and latent space checks)
prediction = pd.read_csv(f"{outputs}/model_comparison/leave_one_cell_type_out.csv")
latent = pd.read_csv(f"{outputs}/model_comparison/latent_checks.csv").set_index("model")
wide = prediction.pivot_table(index=["species", "cell_type"], columns="model", values="r_squared_top_100").reset_index()
model_colors = {"no change": "#999999", "PCA": COLORS["PCA"], "scGen": COLORS["scGen"], "Discover": COLORS["Discover"],
                "Discover, shift from other species": "#8fd19e"}
figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.35))
offsets = np.linspace(-0.3, 0.3, len(model_colors))
for offset, (model_name, color) in zip(offsets, model_colors.items()):
    left.scatter(np.arange(len(wide)) + offset, wide[model_name], color=color, s=22, label=model_name, zorder=3)
labels = [f"{'zf' if species_name == 'zebrafish' else 'mo'}: {cell_type.replace('_', ' ')}"
          for species_name, cell_type in zip(wide["species"], wide["cell_type"])]
left.set_xticks(range(len(wide)), labels, rotation=60, ha="right", fontsize=8)
left.set_ylabel("R² on the 100 most changed genes")
left.set_ylim(0, 1.02)
left.grid(axis="y", alpha=0.3)
left.spines[["top", "right"]].set_visible(False)
left.set_title("a  Predicting held-out injured cells (zf = zebrafish, mo = mouse)", loc="left", fontsize=10)
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, frameon=False, fontsize=8.5)

checks = [("species_accuracy", "species from\nlatent space\n(0.5 is best)"),
          ("mouse_to_zebrafish", "cell types\nmouse to\nzebrafish"),
          ("zebrafish_to_mouse", "cell types\nzebrafish to\nmouse")]
width = 0.26
for position, model_name in enumerate(["PCA", "scGen", "Discover"]):
    values = [latent.loc[model_name, column] for column, _ in checks]
    right.bar(np.arange(len(checks)) + (position - 1) * width, values, width=width - 0.02,
              color=COLORS[model_name], label=model_name)
right.axhline(0.5, color="black", linewidth=0.7)
right.set_xticks(range(len(checks)), [label for _, label in checks], fontsize=8.5)
right.set_ylabel("balanced accuracy")
right.set_ylim(0, 1.05)
right.spines[["top", "right"]].set_visible(False)
right.set_title("b  Latent space checks", loc="left", fontsize=10)
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=8.5)
figure.savefig(f"{FIGURE_FOLDER}/model_comparison.png", dpi=200, bbox_inches="tight")
