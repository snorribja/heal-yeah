"""Schematic of how activation (latent shift) is measured: (a) scGen and PCA, one latent space per species;
(b) Discover, one shared space z for both species. Made-up points, for explaining the method only.
Run from src/milestone3/tests/; writes outputs/report_figures/activation_schematic.png."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Arc

FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
UNINJURED_COLOR = "#4c72b0"
INJURED_COLOR = "#dd5a2b"
ARM_COLORS = {"zebrafish regenerating": "#2a9d55", "mouse regenerating": "#2f6fbf", "mouse scarring": "#c8632b"}
random = np.random.default_rng(0)


def cloud(center, spread, number_of_cells=250):
    return random.normal(center, spread, size=(number_of_cells, 2))


def ellipse(axis, center, spread, color, line_style="-"):
    axis.add_patch(Ellipse(center, 4 * spread[0], 4 * spread[1], fill=False, edgecolor=color, linewidth=1.3, linestyle=line_style))


def arrow(axis, start, end, color, width=2.2):
    axis.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, linewidth=width, mutation_scale=16))


figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(wspace=0.25))

# (a) scGen and PCA: one space per species, one study, one cell type
uninjured_center, injured_center = np.array([0.0, 0.0]), np.array([5.0, 2.0])
spread = np.array([1.6, 1.0])        # SD of the uninjured cells in each latent dimension
for center, color in [(uninjured_center, UNINJURED_COLOR), (injured_center, INJURED_COLOR)]:
    left.scatter(*cloud(center, spread).T, s=4, color=color, alpha=0.3, linewidths=0)
    ellipse(left, center, spread, color)
    left.scatter(*center, marker="X", s=110, color=color, edgecolor="black", zorder=4)
arrow(left, uninjured_center, injured_center, "black")
left.text(2.2, 1.9, "shift $\\delta$", fontsize=10, fontweight="bold", rotation=21)
# the uninjured SD in each dimension, used to scale the shift
left.annotate("", xy=(0, -3.6), xytext=(spread[0], -3.6), arrowprops=dict(arrowstyle="<->", color=UNINJURED_COLOR))
left.text(spread[0] / 2, -4.2, "SD $\\sigma_1$", color=UNINJURED_COLOR, ha="center", va="top", fontsize=9)
left.annotate("", xy=(-3.5, 0), xytext=(-3.5, spread[1]), arrowprops=dict(arrowstyle="<->", color=UNINJURED_COLOR))
left.text(-3.8, spread[1] / 2, "SD $\\sigma_2$", color=UNINJURED_COLOR, ha="right", va="center", fontsize=9)
left.text(0, 3.1, "uninjured", color=UNINJURED_COLOR, ha="center", fontweight="bold")
left.text(5, 5.1, "injured", color=INJURED_COLOR, ha="center", fontweight="bold")
left.text(0.03, 0.03, "activation $A = \\sqrt{\\mathrm{mean}_k\\,(\\delta_k / \\sigma_k)^2}$", transform=left.transAxes, fontsize=10,
          bbox=dict(facecolor="white", edgecolor="#cccccc"))
left.set_title("(a) scGen and PCA: a separate space for each species", fontsize=10, loc="left")
left.set_xlim(-6.5, 9.5)
left.set_ylim(-6.5, 6.5)

# (b) Discover: both species in the same shared space z
starts = {"zebrafish regenerating": np.array([0.0, 0.5]), "mouse regenerating": np.array([0.6, -0.6]), "mouse scarring": np.array([0.6, -0.6])}
ends = {"zebrafish regenerating": np.array([3.4, 4.6]), "mouse regenerating": np.array([4.9, 2.1]), "mouse scarring": np.array([4.6, -3.4])}
right.scatter(*cloud([0.0, 0.5], [1.4, 1.0], 200).T, s=4, color="#999999", alpha=0.25, linewidths=0)
right.scatter(*cloud([0.6, -0.6], [1.4, 1.0], 200).T, s=4, color="#999999", alpha=0.25, linewidths=0)
right.text(-3.0, -2.6, "uninjured cells\n(both species)", fontsize=8.5, color="#666666", ha="center")
for arm, color in ARM_COLORS.items():
    right.scatter(*cloud(ends[arm], [0.9, 0.7], 120).T, s=4, color=color, alpha=0.3, linewidths=0)
    arrow(right, starts[arm], ends[arm], color)
right.text(5.6, 4.6, "zebrafish\nregenerating", color=ARM_COLORS["zebrafish regenerating"], fontsize=9, fontweight="bold", ha="center")
right.text(6.4, 1.4, "mouse\nregenerating", color=ARM_COLORS["mouse regenerating"], fontsize=9, fontweight="bold", ha="center")
right.text(6.6, -3.4, "mouse\nscarring", color=ARM_COLORS["mouse scarring"], fontsize=9, fontweight="bold", ha="center")
# small inset: the shifts compared as directions from one starting point
inset = right.inset_axes([0.02, 0.66, 0.3, 0.32])
for arm in ARM_COLORS:
    direction = ends[arm] - starts[arm]
    direction = direction / np.linalg.norm(direction)
    inset.annotate("", xy=direction, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ARM_COLORS[arm], linewidth=1.6))
first = np.degrees(np.arctan2(*(ends["mouse regenerating"] - starts["mouse regenerating"])[::-1]))
second = np.degrees(np.arctan2(*(ends["zebrafish regenerating"] - starts["zebrafish regenerating"])[::-1]))
inset.add_patch(Arc((0, 0), 0.9, 0.9, theta1=first, theta2=second, color="black", linewidth=1))
inset.text(0.5, 0.42, "$\\theta$", fontsize=10)
inset.set_xlim(-0.2, 1.15)
inset.set_ylim(-1.05, 1.0)
inset.set_xticks([])
inset.set_yticks([])
inset.text(0.97, 0.04, "directions only", transform=inset.transAxes, fontsize=7.5, ha="right", color="#666666")
right.text(0.03, 0.03, "same activation $A$ per arm, plus\ndirection: $\\cos\\theta$ between arms (1 = same way)",
           transform=right.transAxes, fontsize=9.5, bbox=dict(facecolor="white", edgecolor="#cccccc"))
right.set_title("(b) Discover: both species in one shared space $z$", fontsize=10, loc="left")
right.set_xlim(-6.5, 9.5)
right.set_ylim(-6.5, 6.5)

for axis in (left, right):
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("latent dimension 1")
    axis.set_ylabel("latent dimension 2")
    axis.set_aspect("equal")
figure.savefig(FIGURE_FOLDER / "activation_schematic.png", dpi=200, bbox_inches="tight")
