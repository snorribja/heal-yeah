"""Compact architecture diagrams of scCODA, scGen and DisCoVR (one small panel each), for the poster.
Run from src/final/tests/; writes outputs/report_figures/architecture_icons.png (all three side by side),
architecture_icons_vertical.png (stacked)
and architecture_icon_scCODA.png, architecture_icon_scGen.png, architecture_icon_Discover.png."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Circle

FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
INPUT_COLOR = "#c6dbef"
ENCODER_COLOR = "#deebf7"
DECODER_COLOR = "#fdebd0"
OUTPUT_COLOR = "#fdd0a2"
SHARED_COLOR = "#2a9d55"
SPECIES_COLOR = "#8e6bbf"
CELL_TYPE_COLORS = ["#e3a33b", "#c8632b", "#2f6fbf", "#8fbf6b"]


def box(axis, x, y, width, height, color, text="", text_color="black", font_size=10):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.1",
                                  facecolor=color, edgecolor="black", linewidth=1.1, zorder=3))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=font_size, color=text_color, zorder=4)


def trapezoid(axis, x_left, x_right, y_center, height_left, height_right, color):
    corners = [(x_left, y_center - height_left / 2), (x_right, y_center - height_right / 2),
               (x_right, y_center + height_right / 2), (x_left, y_center + height_left / 2)]
    axis.add_patch(Polygon(corners, closed=True, facecolor=color, edgecolor="black", linewidth=1.1, zorder=3))


def arrow(axis, start, end, color="black", style="-"):
    axis.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, linestyle=style, linewidth=1.2,
                                                            mutation_scale=11), zorder=2)


def setup(axis, title):
    axis.set_xlim(-0.1, 6)
    axis.set_ylim(-0.2, 4)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(title, fontsize=12, fontweight="bold")


def graph_node(axis, center, label, observed, description, font_size=11, after_training=False):
    """One node of a graphical model: filled = observed, white = estimated.
    after_training=True draws it grey and dashed (computed from the trained model, not part of it)."""
    edge_color, line_style = ("#888888", "--") if after_training else ("black", "-")
    axis.add_patch(Circle(center, 0.3, facecolor=INPUT_COLOR if observed else "white", edgecolor=edge_color, linestyle=line_style,
                          linewidth=1.2, zorder=3))
    axis.text(*center, label, ha="center", va="center", fontsize=font_size, zorder=4, color="#555555" if after_training else "black")
    axis.text(center[0] + 0.4, center[1], description, ha="left", va="center", fontsize=8.5)


def graph_arrow(axis, start, end, after_training=False):
    start, end = np.array(start, float), np.array(end, float)
    direction = (end - start) / np.linalg.norm(end - start)
    if after_training:
        arrow(axis, start + direction * 0.3, end - direction * 0.32, color="#888888", style="--")
    else:
        arrow(axis, start + direction * 0.3, end - direction * 0.32)


def draw_sccoda(axis):
    setup(axis, "scCODA")
    # left: the graphical model
    outcome, change, injured = (0.25, 3.4), (0.25, 2.3), (2.0, 2.3)
    concentration, counts = (1.1, 1.25), (1.1, 0.2)
    graph_node(axis, outcome, "$c_s$", True, "outcome")
    graph_node(axis, change, "$\\beta_{c,t}$", False, "change", font_size=8.5)
    graph_node(axis, injured, "$p_s$", True, "injured?")
    graph_node(axis, concentration, "$\\lambda_s$", False, "concentration")
    graph_node(axis, counts, "$n_s$", True, "cell counts")
    graph_arrow(axis, outcome, change)
    graph_arrow(axis, change, concentration)
    graph_arrow(axis, injured, concentration)
    graph_arrow(axis, concentration, counts)

    # right: how shares become changes. Shares of each cell type before and after injury ...
    uninjured_shares, injured_shares = [0.45, 0.15, 0.25, 0.15], [0.42, 0.33, 0.14, 0.11]
    for x, shares in [(3.7, uninjured_shares), (4.4, injured_shares)]:
        bottom = 2.2
        for share, color in zip(shares, CELL_TYPE_COLORS):
            axis.add_patch(plt.Rectangle((x, bottom), 0.4, share * 1.5, facecolor=color, edgecolor="white", linewidth=0.5))
            bottom += share * 1.5
    axis.text(3.9, 2.05, "before", ha="center", va="top", fontsize=7.5)
    axis.text(4.6, 2.05, "after", ha="center", va="top", fontsize=7.5)
    axis.text(4.95, 3.0, "shares", ha="left", va="center", fontsize=8.5)
    arrow(axis, (4.25, 1.75), (4.25, 1.4))
    # ... become log changes, measured against the reference type (fibroblast, change 0)
    zero_x = 3.95
    axis.plot([zero_x, zero_x], [0.05, 1.3], color="#777777", linewidth=0.8)
    for number, (before, after) in enumerate(zip(uninjured_shares, injured_shares)):
        log_change = np.log((after / injured_shares[0]) / (before / uninjured_shares[0]))
        y = 1.15 - number * 0.3
        axis.plot([zero_x, zero_x + 0.6 * log_change], [y, y], color=CELL_TYPE_COLORS[number], linewidth=4.5, solid_capstyle="butt")
    axis.text(zero_x - 0.08, 1.15, "ref.", ha="right", va="center", fontsize=7)
    axis.text(4.75, 0.55, "$\\beta_t$ = log change\nin share vs\nreference", ha="left", va="center", fontsize=7.5)


def draw_scgen(axis):
    setup(axis, "scGen")
    # left: the graphical model
    outcome, change, injured, cell_type = (0.25, 3.4), (0.25, 2.3), (1.45, 2.3), (2.65, 2.3)
    latent, expression = (1.45, 1.25), (1.45, 0.2)
    graph_node(axis, outcome, "$c_s$", True, "outcome")
    graph_node(axis, change, "$\\delta_{c,t}$", False, "", font_size=8.5, after_training=True)
    graph_node(axis, injured, "$p_s$", True, "")
    graph_node(axis, cell_type, "$t_i$", True, "")
    graph_node(axis, latent, "$z_i$", False, "latent")
    graph_node(axis, expression, "$x_i$", True, "genes")
    axis.text(1.45, 2.7, "injured?", ha="center", va="bottom", fontsize=8.5)
    axis.text(2.65, 2.7, "cell type", ha="center", va="bottom", fontsize=8.5)
    axis.text(0.12, 1.85, "change in\nactivation", ha="center", va="top", fontsize=7.5)
    # the labels c, p and t are known but not used in training: delta is averaged from z afterwards
    graph_arrow(axis, outcome, change, after_training=True)
    graph_arrow(axis, change, latent, after_training=True)
    graph_arrow(axis, injured, latent, after_training=True)
    graph_arrow(axis, cell_type, latent, after_training=True)
    graph_arrow(axis, latent, expression)
    axis.text(1.95, 0.72, "decoder", ha="left", va="center", fontsize=7.5, color="#555555")

    # right: the network that links z and x
    box(axis, 3.55, 1.55, 0.3, 1.0, INPUT_COLOR, "$x$", font_size=8)
    trapezoid(axis, 3.95, 4.4, 2.05, 1.0, 0.45, ENCODER_COLOR)
    box(axis, 4.5, 1.8, 0.5, 0.5, "white", "$z$", font_size=9)
    trapezoid(axis, 5.1, 5.55, 2.05, 0.45, 1.0, DECODER_COLOR)
    box(axis, 5.65, 1.55, 0.3, 1.0, OUTPUT_COLOR, "$\\hat{x}$", font_size=8)
    axis.text(4.75, 1.3, "encoder | decoder", ha="center", va="top", fontsize=7.5)
    axis.text(3.5, 0.55, "solid: scGen (trained)", ha="left", va="center", fontsize=7.5)
    axis.text(3.5, 0.05, "dashed: used only after\ntraining, to get $\\delta$", ha="left", va="center", fontsize=7.5, color="#666666")
    axis.text(4.75, 3.05, "injury = shift $\\delta$\nin $z$", ha="center", va="center", fontsize=8.5)


def draw_discover(axis, show_adversary=True):
    setup(axis, "DisCoVR")
    box(axis, 0.0, 1.2, 0.5, 1.9, INPUT_COLOR, "$x$")
    box(axis, 0.0, 0.25, 0.5, 0.65, "#e8def5", "$y$", font_size=9)
    trapezoid(axis, 0.95, 1.55, 2.8, 1.0, 0.5, ENCODER_COLOR)
    trapezoid(axis, 0.95, 1.55, 1.25, 1.0, 0.5, ENCODER_COLOR)
    box(axis, 1.75, 2.5, 0.6, 0.6, SHARED_COLOR, "$z$", text_color="white", font_size=11)
    box(axis, 1.75, 0.95, 0.6, 0.6, SPECIES_COLOR, "$w$", text_color="white", font_size=11)
    arrow(axis, (0.5, 2.7), (0.95, 2.8))
    arrow(axis, (0.5, 1.55), (0.95, 1.4))
    arrow(axis, (0.5, 0.6), (0.95, 1.05))
    arrow(axis, (1.55, 2.8), (1.75, 2.8))
    arrow(axis, (1.55, 1.25), (1.75, 1.25))
    # decoder from z and w
    trapezoid(axis, 2.8, 3.6, 1.6, 0.5, 1.0, DECODER_COLOR)
    arrow(axis, (2.35, 2.6), (2.8, 1.75))
    arrow(axis, (2.35, 1.25), (2.8, 1.45))
    box(axis, 3.8, 1.2, 0.45, 0.8, OUTPUT_COLOR, "$\\hat{x}$", font_size=9)
    arrow(axis, (3.6, 1.6), (3.8, 1.6))
    # decoder from z only, then the adversary
    trapezoid(axis, 2.8, 3.6, 3.2, 0.5, 0.8, DECODER_COLOR)
    arrow(axis, (2.35, 2.95), (2.8, 3.2))
    box(axis, 3.8, 2.85, 0.45, 0.7, OUTPUT_COLOR, "$\\hat{x}_z$", font_size=8)
    arrow(axis, (3.6, 3.2), (3.8, 3.2))
    if show_adversary:
        box(axis, 4.5, 2.8, 1.35, 0.8, "#fbe3e3", "adversary:\nspecies?", font_size=8)
        arrow(axis, (4.25, 3.2), (4.5, 3.2))
    axis.text(1.95 + 0.1, 0.45, "$z$ shared, $w$ species", ha="left", fontsize=8.5)



DRAWINGS = {"scCODA": draw_sccoda, "scGen": draw_scgen, "Discover": draw_discover}

if __name__ == "__main__":
    figure, axes = plt.subplots(1, 3, figsize=(11, 2.9), gridspec_kw=dict(wspace=0.08))
    for axis, draw in zip(axes, DRAWINGS.values()):
        draw(axis)
    figure.savefig(FIGURE_FOLDER / "architecture_icons.png", dpi=250, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(3.9, 9.4), gridspec_kw=dict(hspace=0.22))
    for axis, draw in zip(axes, DRAWINGS.values()):
        draw(axis)
    figure.savefig(FIGURE_FOLDER / "architecture_icons_vertical.png", dpi=250, bbox_inches="tight")
    plt.close(figure)
    for name, draw in DRAWINGS.items():
        figure, axis = plt.subplots(figsize=(3.7, 2.9))
        draw(axis)
        figure.savefig(FIGURE_FOLDER / f"architecture_icon_{name}.png", dpi=250, bbox_inches="tight")
        plt.close(figure)
    print("saved to", FIGURE_FOLDER.resolve())
