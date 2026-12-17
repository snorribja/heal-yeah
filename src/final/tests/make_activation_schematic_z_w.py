"""Schematic of how activation (latent shift) is measured, with both DisCoVR latent spaces:
(a) scGen and PCA, one latent space per species;
(b) DisCoVR shared space z, both species together, arms compared by direction;
(c) DisCoVR species space w, one space where the two species sit apart.
Made-up points, for explaining the method only. The older version without w is make_activation_schematic.py.
Run from the tests/ folder; writes outputs/report_figures/activation_schematic_z_w.png."""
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
GREY = "#999999"
ARM_COLORS = {"zebrafish regenerating": "#2a9d55", "mouse regenerating": "#2f6fbf", "mouse scarring": "#c8632b"}
random = np.random.default_rng(0)


def cloud(center, spread, number_of_cells=250):
    return random.normal(center, spread, size=(number_of_cells, 2))


def ellipse(axis, center, spread, color):
    axis.add_patch(Ellipse(center, 4 * spread[0], 4 * spread[1], fill=False, edgecolor=color, linewidth=1.3))


def arrow(axis, start, end, color, width=2.2):
    axis.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, linewidth=width, mutation_scale=16))


def angle_of(vector):
    return np.degrees(np.arctan2(vector[1], vector[0]))


figure, (left, middle, right) = plt.subplots(1, 3, figsize=(16.5, 4.8), gridspec_kw=dict(wspace=0.22))

# (a) scGen and PCA: one space per species, one study, one cell type
uninjured_center, injured_center = np.array([0.0, 0.0]), np.array([5.0, 2.0])
spread = np.array([1.6, 1.0])        # SD of the uninjured cells in each latent dimension
for center, color in [(uninjured_center, UNINJURED_COLOR), (injured_center, INJURED_COLOR)]:
    left.scatter(*cloud(center, spread).T, s=4, color=color, alpha=0.3, linewidths=0)
    ellipse(left, center, spread, color)
    left.scatter(*center, marker="X", s=110, color=color, edgecolor="black", zorder=4)
arrow(left, uninjured_center, injured_center, "black")
left.text(2.2, 1.9, "shift $\\delta$", fontsize=10, fontweight="bold", rotation=21)
left.annotate("", xy=(0, -3.6), xytext=(spread[0], -3.6), arrowprops=dict(arrowstyle="<->", color=UNINJURED_COLOR))
left.text(spread[0] / 2, -4.2, "SD $\\sigma_1$", color=UNINJURED_COLOR, ha="center", va="top", fontsize=9)
left.annotate("", xy=(-3.5, 0), xytext=(-3.5, spread[1]), arrowprops=dict(arrowstyle="<->", color=UNINJURED_COLOR))
left.text(-3.8, spread[1] / 2, "SD $\\sigma_2$", color=UNINJURED_COLOR, ha="right", va="center", fontsize=9)
left.text(0, 3.1, "uninjured", color=UNINJURED_COLOR, ha="center", fontweight="bold")
left.text(5, 5.1, "injured", color=INJURED_COLOR, ha="center", fontweight="bold")
left.set_title("(a) pPCA, scVI and scGen: a single latent space", fontsize=10, loc="left")
left.set_xlim(-6.5, 9.5)
left.set_ylim(-6.5, 6.5)

# (b) DisCoVR shared space z: both species in the same space, so arms can be compared by direction
origin = np.array([0.3, 0.0])        # one shared uninjured centre: both species overlap in z
starts = {arm: origin for arm in ARM_COLORS}
ends = {"zebrafish regenerating": np.array([3.4, 4.6]), "mouse regenerating": np.array([4.9, 2.1]), "mouse scarring": np.array([4.6, -3.4])}
middle.scatter(*cloud(origin, [1.4, 1.1], 400).T, s=4, color=GREY, alpha=0.25, linewidths=0)
middle.text(-3.0, -2.6, "uninjured cells\n(both species)", fontsize=8.5, color="#666666", ha="center")
for arm, color in ARM_COLORS.items():
    middle.scatter(*cloud(ends[arm], [0.9, 0.7], 120).T, s=4, color=color, alpha=0.3, linewidths=0)
    arrow(middle, starts[arm], ends[arm], color)
middle.text(5.6, 4.6, "zebrafish\nregenerating", color=ARM_COLORS["zebrafish regenerating"], fontsize=9, fontweight="bold", ha="center")
middle.text(6.4, 1.4, "mouse\nregenerating", color=ARM_COLORS["mouse regenerating"], fontsize=9, fontweight="bold", ha="center")
middle.text(6.6, -3.4, "mouse\nscarring", color=ARM_COLORS["mouse scarring"], fontsize=9, fontweight="bold", ha="center")
# angle between the zebrafish and mouse regenerating arms, drawn at the shared starting point
first = angle_of(ends["mouse regenerating"] - origin)
second = angle_of(ends["zebrafish regenerating"] - origin)
middle.add_patch(Arc(origin, 3.0, 3.0, theta1=first, theta2=second, color="black", linewidth=1))
middle.text(origin[0] + 1.6, origin[1] + 1.3, "$\\theta$", fontsize=11)
middle.set_title("(b) DisCoVR and conformal AE: shared space $z$", fontsize=10, loc="left")
middle.set_xlim(-6.5, 9.5)
middle.set_ylim(-6.5, 6.5)

# (c) DisCoVR species space w: one space for all cells, but the two species sit apart in it,
# because w holds what differs between species. Each arm still starts from its own species' uninjured cells.
uninjured_in_w = {"zebrafish": np.array([-2.5, 2.8]), "mouse": np.array([0.5, -2.8])}
w_arms = {"zebrafish regenerating": ("zebrafish", np.array([2.6, 1.4])),
          "mouse regenerating": ("mouse", np.array([3.4, 1.0])), "mouse scarring": ("mouse", np.array([3.0, -2.0]))}
for species, center in uninjured_in_w.items():
    right.scatter(*cloud(center, [1.2, 0.8], 200).T, s=4, color=GREY, alpha=0.25, linewidths=0)
    right.add_patch(Ellipse(center + [1.6, 0.0], 10.5, 4.8, fill=False, edgecolor="#bbbbbb", linestyle="--", linewidth=1))
right.text(-6.0, 5.6, "zebrafish cells", fontsize=9, color="#555555", fontweight="bold")
right.text(-6.0, -5.9, "mouse cells", fontsize=9, color="#555555", fontweight="bold")
right.text(-4.6, 0.9, "uninjured", fontsize=8, color="#666666", ha="center")
right.text(-1.6, -4.9, "uninjured", fontsize=8, color="#666666", ha="center")
for arm, (species, shift) in w_arms.items():
    start, end = uninjured_in_w[species], uninjured_in_w[species] + shift
    right.scatter(*cloud(end, [0.6, 0.45], 80).T, s=4, color=ARM_COLORS[arm], alpha=0.35, linewidths=0)
    arrow(right, start, end, ARM_COLORS[arm])
    right.text(end[0] + 0.9, end[1], arm.split()[1], color=ARM_COLORS[arm], fontsize=9, fontweight="bold", va="center")
right.text(0.97, 0.5, "species apart", transform=right.transAxes, fontsize=8, color="#666666", ha="right", va="center")
right.set_title("(c) DisCoVR and conformal AE: species space $w$", fontsize=10, loc="left")
right.set_xlim(-6.5, 9.5)
right.set_ylim(-6.5, 6.5)

for axis in (left, middle, right):
    axis.set_xlabel("latent dimension 1")
    axis.set_ylabel("latent dimension 2")
for axis in (left, middle, right):
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect("equal")
figure.savefig(FIGURE_FOLDER / "activation_schematic_z_w.png", dpi=200, bbox_inches="tight")
