"""Appendix figure: MIG(w;z) against the number of nearest neighbours k used to estimate mutual information.
Run from src/final/tests/ after check_block_mic_neighbours.py. Writes figures/mig_neighbour_test_paper.png/.pdf."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"DisCoVR": "#2a9d55", "conformal AE": "#8e5ab5"}
table = pd.read_csv("../outputs/disentanglement/block_mic_neighbours.csv")
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
panels = [("species", "mig", "A. Species, MIG(w;z)", "MIG(w;z)", (-0.05, 1)),
          ("cell_type", "mig", "B. Cell type, MIG(w;z)", "MIG(w;z)", (-0.5, 0.5)),
          ("species", "share", "C. Species information", "share of H(species)", (0, 1.05))]
for axis, (factor, value, title, label, limits) in zip(axes, panels):
    rows = table[table["factor"] == factor]
    for model, color in COLORS.items():
        for column, style in ([("mig", "-")] if value == "mig" else [("share_in_w", "--"), ("share_in_z", "-")]):
            summary = rows[rows["model"] == model].groupby("neighbours")[column].agg(["mean", "std"])
            axis.errorbar(summary.index, summary["mean"], summary["std"], color=color, linestyle=style, marker="o", markersize=3.5,
                          linewidth=1.4, capsize=2, label=model if value == "mig" else f"{model} {column[-1]}")
    axis.axvline(20, color="#999999", linewidth=0.8, linestyle=":", zorder=0)
    if factor == "cell_type":
        axis.axhline(0, color="#999999", linewidth=0.8, zorder=0)
    axis.set_xscale("log")
    ticks = sorted(rows["neighbours"].unique())
    axis.set_xticks(ticks, [f"{tick:,}" for tick in ticks], rotation=45)
    axis.minorticks_off()
    axis.set(ylim=limits, xlabel="nearest neighbours (k)", ylabel=label)
    axis.set_title(title, fontsize=8.5, loc="left")
    axis.spines[["top", "right"]].set_visible(False)
axes[0].legend(handles=[plt.Line2D([], [], color=color, marker="o", markersize=3.5, label=model) for model, color in COLORS.items()],
               frameon=False, fontsize=7.5, loc="upper left")
axes[2].legend(handles=[plt.Line2D([], [], color="black", linestyle=style, label=part) for part, style in [("in $w$", "--"), ("in $z$", "-")]],
               frameon=False, fontsize=7.5, loc="lower left", handlelength=2.6)
for extension in ["png", "pdf"]:
    figure.savefig(f"../figures/mig_neighbour_test_paper.{extension}", dpi=300)
print(table.groupby(["factor", "model", "neighbours"])["mig"].std().max())
