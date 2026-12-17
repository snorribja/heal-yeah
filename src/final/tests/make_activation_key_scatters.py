"""Three key model comparisons of pooled activation (one dot = one cell type in one arm), from the all-cells run.
(a) linear baseline vs our main model, (b) two ways of building a shared space z, (c) shared z vs species w in DisCoVR.
Reads outputs/activation_all_cells/activation_pooled.csv; writes outputs/report_figures/activation_key_scatters.png."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

POOLED_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../outputs/activation_all_cells/activation_pooled.csv")
FIGURE_FOLDER = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
ARM_COLORS = {"zebrafish regenerating": "#2a9d55", "mouse regenerating": "#2f6fbf", "mouse scarring": "#c8632b"}
PAIRS = [("pPCA", "DisCoVR z", "(a) linear baseline vs DisCoVR"),
         ("conformal AE z", "DisCoVR z", "(b) two shared spaces z"),
         ("DisCoVR w", "DisCoVR z", "(c) DisCoVR species w vs shared z")]

pooled = pd.read_csv(POOLED_FILE)
wide = pooled.pivot_table(index=["cell_type", "arm"], columns="model", values="activation").reset_index()

figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw=dict(wspace=0.32))
for axis, (x_model, y_model, title) in zip(axes, PAIRS):
    both = wide.dropna(subset=[x_model, y_model])
    for arm, color in ARM_COLORS.items():
        rows = both[both["arm"] == arm]
        axis.scatter(rows[x_model], rows[y_model], s=28, color=color, edgecolor="white", linewidth=0.5, label=arm)
    correlation = spearmanr(both[x_model], both[y_model])[0]
    axis.set_title(f"{title}\nSpearman {correlation:.2f} (n = {len(both)})", fontsize=10, loc="left")
    axis.set_xlabel(f"{x_model} activation")
    axis.set_ylabel(f"{y_model} activation")
    axis.grid(alpha=0.3)
    axis.spines[["top", "right"]].set_visible(False)
axes[-1].legend(title="arm", frameon=False, loc="upper left", bbox_to_anchor=(1.03, 1.0))
figure.savefig(FIGURE_FOLDER / "activation_key_scatters.png", dpi=200, bbox_inches="tight")
