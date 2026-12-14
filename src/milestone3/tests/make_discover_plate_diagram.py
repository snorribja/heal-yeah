"""Plate diagram (graphical model) of Discover, in the style of milestone2/make_graphical_model_split.py.
Run from src/milestone3/tests/; writes outputs/report_figures/discover_plate_diagram.png and .pdf."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
plt.rcParams["mathtext.fontset"] = "cm"

FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
OBSERVED_COLOR, TITLE_COLOR = "#6baed6", "#1f6fa5"
SHARED_COLOR, SPECIES_COLOR = "#2a9d55", "#8e6bbf"
RADIUS = 0.5


def node(axis, center, label, observed, description=None, side="right", edge_color="black"):
    axis.add_patch(Circle(center, RADIUS, facecolor=OBSERVED_COLOR if observed else "white", edgecolor=edge_color, linewidth=1.8, zorder=3))
    axis.text(*center, label, ha="center", va="center", fontsize=19, zorder=4)
    if description is None:
        return
    if side == "right":
        axis.text(center[0] + RADIUS + 0.15, center[1], description, ha="left", va="center", fontsize=10.5)
    elif side == "left":
        axis.text(center[0] - RADIUS - 0.15, center[1], description, ha="right", va="center", fontsize=10.5)
    elif side == "above":
        axis.text(center[0], center[1] + RADIUS + 0.12, description, ha="center", va="bottom", fontsize=10.5)
    else:
        axis.text(center[0], center[1] - RADIUS - 0.12, description, ha="center", va="top", fontsize=10.5)


def arrow(axis, start, end, dashed=False, bend=0.0, color="black"):
    start, end = np.array(start, float), np.array(end, float)
    direction = (end - start) / np.linalg.norm(end - start)
    axis.add_patch(FancyArrowPatch(start + direction * RADIUS, end - direction * (RADIUS + 0.03), arrowstyle="-|>",
                                   mutation_scale=14, linewidth=1.4, color=color, linestyle="--" if dashed else "-",
                                   connectionstyle=f"arc3,rad={bend}", zorder=2))


def plate(axis, x_start, y_start, x_end, y_end, label):
    axis.add_patch(FancyBboxPatch((x_start, y_start), x_end - x_start, y_end - y_start, boxstyle="round,pad=0,rounding_size=0.15",
                                  facecolor="none", edgecolor="#555555", linewidth=1.2, zorder=1))
    axis.text(x_end - 0.12, y_start + 0.1, label, ha="right", va="bottom", fontsize=10, color="#444444")


figure, axis = plt.subplots(figsize=(8.6, 7.6))
plt.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.06)
axis.set_xlim(0, 11)
axis.set_ylim(-2.0, 8.3)
axis.set_aspect("equal")
axis.axis("off")
axis.set_title("DisCoVR: shared part $z$ and species part $w$", fontsize=14, fontweight="bold", color=TITLE_COLOR, pad=4)

plate(axis, 0.4, 0.6, 8.6, 8.1, r"cells $i=1,\dots,N$")
species, shared, specific = (1.7, 2.3), (4.3, 6.1), (4.3, 2.3)
library_size, expression, decoder = (7.2, 6.1), (7.2, 4.2), (9.9, 4.2)
node(axis, species, r"$y_i$", True, "species\n(zebrafish or mouse)", "below")
node(axis, shared, r"$z_i$", False, "shared part\n(both species)", "above", edge_color=SHARED_COLOR)
node(axis, specific, r"$w_i$", False, "species part", "below", edge_color=SPECIES_COLOR)
node(axis, library_size, r"$\ell_i$", True, "total counts", "above")
node(axis, expression, r"$x_i$", True, "gene counts\n($G$ genes)", "below")
node(axis, decoder, r"$\theta$", False, "decoder\nweights", "below")

# generative model (solid)
arrow(axis, species, specific)
arrow(axis, shared, expression)
arrow(axis, specific, expression)
arrow(axis, library_size, expression)
arrow(axis, decoder, expression)
axis.text(3.0, 2.5, "prior mean", ha="center", va="bottom", fontsize=9.5, color="#333333")
# the prior mean of w is the mean of z over cells of the same species
arrow(axis, shared, specific, dashed=False, bend=0.0, color="#999999")
axis.text(4.45, 4.2, "mean $z$ of\nspecies $y_i$", ha="left", va="center", fontsize=9.5, color="#777777")
# inference (dashed): the two encoders
arrow(axis, expression, shared, dashed=True, bend=0.25, color=SHARED_COLOR)
arrow(axis, expression, specific, dashed=True, bend=-0.25, color=SPECIES_COLOR)
arrow(axis, species, specific, dashed=True, bend=0.45, color=SPECIES_COLOR)

axis.text(5.5, -0.15, r"$z_i\sim\mathcal{N}(0,I),\ \ w_i\sim\mathcal{N}(\bar z_{y_i},I),\ \ x_i\sim\mathrm{NB}\left(\ell_i\,\mathrm{decoder}_\theta(z_i,w_i),\ \phi\right)$",
          ha="center", fontsize=12.5)
axis.text(5.5, -1.3, "Dashed: encoders $q(z\\mid x)$ and $q(w\\mid x,y)$. A second decoder rebuilds $x_i$ from $z_i$ alone,\n"
          "and an adversary trained on that output makes $z$ keep no species signal.",
          ha="center", va="center", fontsize=10.5, color="#333333")

legend = figure.add_axes([0.08, 0.0, 0.84, 0.05])
legend.axis("off")
legend.set_xlim(0, 1)
legend.set_ylim(0, 1)
legend.scatter([0.03], [0.5], s=260, c=OBSERVED_COLOR, edgecolors="black", linewidths=1.3)
legend.text(0.065, 0.5, "observed", va="center", fontsize=12)
legend.scatter([0.29], [0.5], s=260, c="white", edgecolors="black", linewidths=1.3)
legend.text(0.325, 0.5, "estimated", va="center", fontsize=12)
legend.plot([0.55, 0.64], [0.5, 0.5], color="black", linestyle="--", linewidth=1.4)
legend.text(0.66, 0.5, "inference (encoder)", va="center", fontsize=12)

figure.savefig(FIGURE_FOLDER / "discover_plate_diagram.png", dpi=200)
figure.savefig(FIGURE_FOLDER / "discover_plate_diagram.pdf")
print("saved to", FIGURE_FOLDER.resolve())
