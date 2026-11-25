"""Latent shift of fibroblasts in the three arms (zebrafish regenerating, mouse regenerating, mouse scarring),
one figure for scGen and one for PCA. These models have a separate latent space for each species, so each arm
gets its own panel. Uses the models saved in data/models/public_six_studies/ (no refitting).
Run from src/milestone3/tests/; writes outputs/report_figures/latent_shift_arms_<model>.png."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append("../modules")
sys.path.append("../modules/draft")
import preprocess_data
import scGen
import injury_response
import tendon

CELL_TYPE = "fibroblast"
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
UNINJURED_COLOR = "#4c72b0"
# (study, outcome, panel title, color of the injured cells)
ARMS = [("GSE137971", "regenerating", "Zebrafish regenerating\n(fin)", "#2a9d55"),
        ("GSE135985", "regenerating", "Mouse regenerating\n(digit tip, distal)", "#2f6fbf"),
        ("GSE135985", "scarring", "Mouse scarring\n(digit tip, proximal)", "#c8632b")]

cells = injury_response.load_cells(preprocess_data.ACCESSIONS)
models = tendon.load_models()
latents = injury_response.embed(models, cells)
cell_info = cells.obs.copy()

for model_name in ["scGen", "PCA"]:
    latent = latents[model_name]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
    for axis, (study, outcome, title, color) in zip(axes, ARMS):
        plane = scGen.latent_plane(latent, cell_info, CELL_TYPE, study, outcome)
        # activation A for these same cells (all injury phases together)
        is_type = (cell_info["cell_type"] == CELL_TYPE).to_numpy() & (cell_info["study"] == study).to_numpy()
        is_injured = cell_info["injured"].astype(bool).to_numpy()
        injured = is_type & is_injured & (cell_info["outcome"] == outcome).to_numpy()
        uninjured = is_type & ~is_injured & cell_info["group"].isin(cell_info["group"][injured].unique()).to_numpy()
        shift, spread = scGen.shift_and_spread(latent, cell_info, injured, uninjured)
        activation = scGen.activation_size(shift, spread)

        axis.scatter(*plane["uninjured"].T, s=3, color=UNINJURED_COLOR, alpha=0.2, rasterized=True)
        scGen.draw_ellipses(axis, plane["uninjured"], UNINJURED_COLOR, filled=False, line_style="--")
        axis.scatter(*plane["injured"].T, s=3, color=color, alpha=0.3, rasterized=True)
        scGen.draw_ellipses(axis, plane["injured"], color, filled=True)
        axis.annotate("", xy=plane["shift"], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="black", linewidth=2.2))
        axis.scatter([0], [0], marker="X", s=100, color=UNINJURED_COLOR, edgecolor="black", zorder=4)
        axis.scatter([plane["shift"][0]], [plane["shift"][1]], marker="X", s=100, color=color, edgecolor="black", zorder=4)
        axis.set_title(f"{title}\nactivation A = {activation:.2f}", fontsize=10, color=color, fontweight="bold")
        axis.axhline(0, color="#dddddd", linewidth=0.6, zorder=0)
        axis.axvline(0, color="#dddddd", linewidth=0.6, zorder=0)
        axis.set_xlabel("latent axis along the injury shift")
        print(model_name, study, outcome, "activation", round(activation, 3), "shift size", round(plane["shift_size"], 2))
    axes[0].set_ylabel("latent axis at right angles to the shift")
    handles = [plt.Line2D([], [], color=UNINJURED_COLOR, linestyle="--", label="uninjured cells (dashed ellipses)"),
               plt.Line2D([], [], color="#555555", label="injured cells (filled ellipses)"),
               plt.Line2D([], [], color="black", marker=">", label="injury shift")]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=9)
    figure.suptitle(f"{model_name}: fibroblast injury shift in each arm (ellipses: 1 and 2 SD)", fontsize=11, y=1.03)
    figure.tight_layout()
    figure.savefig(FIGURE_FOLDER / f"latent_shift_arms_{model_name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
