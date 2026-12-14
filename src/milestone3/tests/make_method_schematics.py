"""Simple schematics of the three methods: (a) scCODA, (b) scGen, (c) Discover. Made-up numbers, for explaining
the methods only. Run from src/milestone3/tests/; writes outputs/report_figures/method_schematics.png (all three)
and method_schematic_scCODA.png, method_schematic_scGen.png, method_schematic_Discover.png (one each)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Circle

FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
UNINJURED_COLOR = "#4c72b0"
INJURED_COLOR = "#dd5a2b"
EXPRESSION_COLOR = "#c6dbef"
ENCODER_COLOR = "#deebf7"
DECODER_COLOR = "#fdebd0"
SHARED_COLOR = "#2a9d55"
SPECIES_COLOR = "#8e6bbf"
GREY = "#555555"
CELL_TYPE_COLORS = {"fibroblast": "#e3a33b", "macrophage": "#c8632b", "endothelial": "#2f6fbf", "keratinocyte": "#8fbf6b"}
random = np.random.default_rng(0)


# ---------------- small drawing helpers ----------------
def box(axis, x, y, width, height, color, text="", font_size=10, text_color="black", bold=False, edge_color="black"):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.12",
                                  facecolor=color, edgecolor=edge_color, linewidth=1.2, zorder=3))
    if text:
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=font_size, color=text_color,
                  fontweight="bold" if bold else "normal", zorder=4)


def trapezoid(axis, x_left, x_right, y_center, height_left, height_right, color, text=""):
    corners = [(x_left, y_center - height_left / 2), (x_right, y_center - height_right / 2),
               (x_right, y_center + height_right / 2), (x_left, y_center + height_left / 2)]
    axis.add_patch(Polygon(corners, closed=True, facecolor=color, edgecolor="black", linewidth=1.2, zorder=3))
    if text:
        axis.text((x_left + x_right) / 2, y_center, text, ha="center", va="center", fontsize=10, zorder=4)


def arrow(axis, start, end, color="black", width=1.5, style="-", layer=2):
    axis.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, linewidth=width,
                                                            linestyle=style, mutation_scale=14), zorder=layer)


def graph_node(axis, center, label, observed, description, font_size=13):
    """One node of a graphical model: filled = observed, white = estimated. Description goes to the right."""
    axis.add_patch(Circle(center, 0.35, facecolor=EXPRESSION_COLOR if observed else "white", edgecolor="black", linewidth=1.3, zorder=3))
    axis.text(*center, label, ha="center", va="center", fontsize=font_size, zorder=4)
    axis.text(center[0] + 0.48, center[1], description, ha="left", va="center", fontsize=9, zorder=4)


def graph_arrow(axis, start, end):
    start, end = np.array(start, float), np.array(end, float)
    direction = (end - start) / np.linalg.norm(end - start)
    arrow(axis, start + direction * 0.35, end - direction * 0.38, layer=4)


def latent_picture(axis, bounds):
    """Small latent space: uninjured cloud, injured cloud and the shift arrow between their means."""
    inset = axis.inset_axes(bounds, transform=axis.transData)
    uninjured_center, injured_center = np.array([0.0, 0.0]), np.array([3.0, 1.6])
    for center, color in [(uninjured_center, UNINJURED_COLOR), (injured_center, INJURED_COLOR)]:
        points = random.normal(center, [0.7, 0.5], size=(70, 2))
        inset.scatter(*points.T, s=5, color=color, alpha=0.45, linewidths=0)
        inset.add_patch(Ellipse(center, 2.8, 2.0, fill=False, edgecolor=color, linewidth=1))
    inset.annotate("", xy=injured_center, xytext=uninjured_center,
                   arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.8, mutation_scale=12))
    inset.text(1.2, 1.25, "$\\delta$", fontsize=13, fontweight="bold", ha="right")
    inset.text(0.0, -1.55, "uninjured", color=UNINJURED_COLOR, ha="center", fontsize=8.5, fontweight="bold")
    inset.text(3.0, 3.0, "injured", color=INJURED_COLOR, ha="center", fontsize=8.5, fontweight="bold")
    inset.set_xlim(-1.8, 4.8)
    inset.set_ylim(-2.1, 3.6)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_facecolor("#f7f7f7")
    return inset


def note(axis, x, y, text, font_size=9.5, color=GREY, align="center"):
    axis.text(x, y, text, ha=align, va="center", fontsize=font_size, color=color)


def setup(axis, title):
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 6)
    axis.axis("off")
    axis.set_title(title, fontsize=12, loc="left", fontweight="bold")


# ---------------- (a) scCODA ----------------
def draw_sccoda(axis):
    setup(axis, "(a) scCODA: which cell types make up more or less of the tissue after injury")
    # left: cell-type shares in each sample (stacked bars)
    shares = {"uninjured": [[0.45, 0.15, 0.25, 0.15], [0.50, 0.12, 0.22, 0.16], [0.47, 0.14, 0.24, 0.15]],
              "injured": [[0.38, 0.32, 0.18, 0.12], [0.36, 0.35, 0.17, 0.12], [0.40, 0.30, 0.19, 0.11]]}
    bar_x = 0.5
    for group, samples in shares.items():
        group_start = bar_x
        for sample in samples:
            bottom = 0.9
            for share, color in zip(sample, CELL_TYPE_COLORS.values()):
                axis.add_patch(plt.Rectangle((bar_x, bottom), 0.45, share * 3.8, facecolor=color, edgecolor="white", linewidth=0.6))
                bottom += share * 3.8
            bar_x += 0.55
        note(axis, (group_start + bar_x - 0.1) / 2, 0.6, group, font_size=9,
             color=UNINJURED_COLOR if group == "uninjured" else INJURED_COLOR)
        bar_x += 0.35
    note(axis, 2.3, 5.15, "cell counts per sample\n(no genes used)", font_size=9.5, color="black")
    for number, (cell_type, color) in enumerate(CELL_TYPE_COLORS.items()):
        axis.add_patch(plt.Rectangle((0.5 + number * 1.42, 0.0), 0.2, 0.2, facecolor=color))
        axis.text(0.75 + number * 1.42, 0.1, cell_type, fontsize=7.5, va="center")
    arrow(axis, (4.6, 2.8), (5.4, 2.8))

    # middle: the model as a graph (filled = observed, white = estimated)
    box(axis, 5.5, 0.75, 5.0, 4.3, "#f3f3f3")
    outcome, change, injured = (6.1, 4.45), (6.1, 3.4), (9.1, 3.4)
    concentration, counts = (7.6, 2.35), (7.6, 1.3)
    graph_node(axis, outcome, "$c_s$", True, "outcome (regenerating\nor scarring)")
    graph_node(axis, change, "$\\beta_{c,t}$", False, "change in\nabundance", font_size=10)
    graph_node(axis, injured, "$p_s$", True, "injured?")
    graph_node(axis, concentration, "$\\lambda_s$", False, "cell-type\nconcentration")
    graph_node(axis, counts, "$n_s$", True, "cell counts\nper type")
    graph_arrow(axis, outcome, change)
    graph_arrow(axis, change, concentration)
    graph_arrow(axis, injured, concentration)
    graph_arrow(axis, concentration, counts)
    axis.text(8.0, 0.45, "$n_s$ ~ DirMult($\\lambda_s$),  $\\log\\lambda_{s,t}$ = baseline$_t$ + $\\beta_{c,t}\\,p_s$,  fitted by MCMC",
              ha="center", va="center", fontsize=9)
    arrow(axis, (10.6, 2.8), (11.4, 2.8))

    # right: change per cell type with credible intervals
    effects = {"fibroblast": None, "macrophage": (1.3, 0.5), "endothelial": (-0.55, 0.45), "keratinocyte": (-0.15, 0.5)}
    zero_x, scale = 13.9, 1.0
    axis.plot([zero_x, zero_x], [0.75, 4.35], color=GREY, linewidth=0.9)
    for number, (cell_type, effect) in enumerate(effects.items()):
        y = 3.9 - number * 0.95
        axis.text(11.6, y, cell_type, fontsize=9, va="center")
        if effect is None:
            axis.text(zero_x + 0.12, y, "reference (0)", fontsize=8.5, va="center", color=GREY)
            continue
        change, half_width = effect
        credible = abs(change) > half_width
        axis.plot([zero_x + (change - half_width) * scale, zero_x + (change + half_width) * scale], [y, y], color="black", linewidth=1.3)
        axis.scatter(zero_x + change * scale, y, s=55, color=CELL_TYPE_COLORS[cell_type], edgecolor="black", zorder=4)
        if credible:
            axis.text(zero_x + change * scale, y + 0.2, "*", fontsize=13, ha="center", va="center")
    note(axis, zero_x, 0.45, "change in share after injury\n(log, with credible interval)", font_size=8.5)
    note(axis, zero_x, 4.85, "* = interval leaves out 0", font_size=8.5)


# ---------------- (b) scGen ----------------
def draw_scgen(axis):
    setup(axis, "(b) scGen: a VAE where injury is a shift $\\delta$ in the latent space")
    box(axis, 0.3, 1.2, 0.9, 3.6, EXPRESSION_COLOR, "genes\n$x$", font_size=10)
    note(axis, 0.75, 0.85, "one cell", font_size=8.5)
    trapezoid(axis, 1.5, 3.1, 3.0, 3.6, 1.4, ENCODER_COLOR, "encoder")
    arrow(axis, (1.2, 3.0), (1.5, 3.0))
    arrow(axis, (3.1, 3.0), (3.6, 3.0))
    latent_picture(axis, [3.7, 1.0, 3.6, 4.0])
    note(axis, 5.5, 0.6, "latent space $z$ (100 dims), prior N(0, I)", font_size=9)
    arrow(axis, (7.4, 3.0), (7.9, 3.0))
    trapezoid(axis, 7.9, 9.5, 3.0, 1.4, 3.6, DECODER_COLOR, "decoder")
    arrow(axis, (9.5, 3.0), (9.8, 3.0))
    box(axis, 9.8, 1.2, 0.9, 3.6, "#fdd0a2", "genes\n$\\hat{x}$", font_size=10)
    note(axis, 10.25, 0.85, "rebuilt cell", font_size=8.5)
    note(axis, 5.5, 5.55, "trained to rebuild every cell: loss = reconstruction error + small KL term", font_size=9)

    box(axis, 11.3, 1.3, 4.5, 3.4, "white", edge_color="#cccccc")
    axis.text(11.5, 4.3, "What we use", fontsize=10.5, fontweight="bold", va="center", zorder=4)
    uses = ["$\\delta$ = mean injured $-$ mean uninjured,\nper cell type (each sample counts once)",
            "activation = size of $\\delta$, scaled\nby the uninjured spread",
            "decode(uninjured + $\\delta$) $-$ decode(uninjured)\n= genes that change with injury"]
    for number, line in enumerate(uses):
        axis.text(11.5, 3.6 - number * 0.95, line, fontsize=9, va="center", zorder=4, linespacing=1.15)


# ---------------- (c) Discover ----------------
def draw_discover(axis):
    setup(axis, "(c) DisCoVR: a VAE that splits each cell into a shared part $z$ and a species part $w$")
    box(axis, 0.3, 1.9, 0.9, 3.0, EXPRESSION_COLOR, "genes\n$x$")
    box(axis, 0.3, 0.35, 0.9, 1.05, "#e8def5", "species\n$y$", font_size=9)
    trapezoid(axis, 1.6, 3.0, 4.1, 1.6, 0.8, ENCODER_COLOR, "encoder")
    trapezoid(axis, 1.6, 3.0, 1.6, 1.6, 0.8, ENCODER_COLOR, "encoder")
    arrow(axis, (1.2, 3.8), (1.6, 4.1))
    arrow(axis, (1.2, 2.9), (1.6, 1.9))
    arrow(axis, (1.2, 0.9), (1.6, 1.35))
    box(axis, 3.4, 3.65, 1.3, 0.9, SHARED_COLOR, "shared $z$", text_color="white", bold=True)
    box(axis, 3.4, 1.15, 1.3, 0.9, SPECIES_COLOR, "species $w$", text_color="white", bold=True)
    arrow(axis, (3.0, 4.1), (3.4, 4.1))
    arrow(axis, (3.0, 1.6), (3.4, 1.6))
    note(axis, 4.05, 0.7, "prior of $w$: centred on\nthe species' mean $z$", font_size=8.5)

    # full decoder from z and w
    trapezoid(axis, 6.0, 7.6, 2.6, 0.8, 1.8, DECODER_COLOR, "decoder")
    arrow(axis, (4.7, 4.0), (6.0, 2.85))
    arrow(axis, (4.7, 1.6), (6.0, 2.35))
    box(axis, 8.0, 1.8, 0.8, 1.6, "#fdd0a2", "$\\hat{x}$")
    arrow(axis, (7.6, 2.6), (8.0, 2.6))
    note(axis, 6.8, 1.35, "from $z$ and $w$ (weight 0.9)", font_size=8.5)

    # decoder from z only, and the adversary
    trapezoid(axis, 6.0, 7.6, 4.9, 0.8, 1.4, DECODER_COLOR, "decoder")
    arrow(axis, (4.7, 4.3), (6.0, 4.9))
    box(axis, 8.0, 4.4, 0.8, 1.0, "#fdd0a2", "$\\hat{x}_z$")
    arrow(axis, (7.6, 4.9), (8.0, 4.9))
    note(axis, 6.8, 5.8, "from $z$ only (weight 0.1)", font_size=8.5)
    box(axis, 9.3, 4.35, 1.9, 1.1, "#fbe3e3", "adversary:\nwhich species?", font_size=9)
    arrow(axis, (8.8, 4.9), (9.3, 4.9))
    note(axis, 10.25, 3.75, "encoders are trained so it\ncannot tell (50/50), so $z$\nkeeps no species signal", font_size=8.5)

    box(axis, 11.6, 1.3, 4.2, 3.4, "white", edge_color="#cccccc")
    axis.text(11.8, 4.3, "What we use", fontsize=10.5, fontweight="bold", va="center", zorder=4)
    uses = ["injury shift $\\delta$ in $z$ per cell type,\nsame activation as scGen",
            "both species share $z$, so their\nshifts can be compared: $\\cos\\theta$",
            "$w$ holds what differs between\nzebrafish and mouse"]
    for number, line in enumerate(uses):
        axis.text(11.8, 3.6 - number * 0.95, line, fontsize=9, va="center", zorder=4, linespacing=1.15)


# ---------------- save ----------------
DRAWINGS = {"scCODA": draw_sccoda, "scGen": draw_scgen, "Discover": draw_discover}

figure, axes = plt.subplots(3, 1, figsize=(13, 15), gridspec_kw=dict(hspace=0.18))
for axis, draw in zip(axes, DRAWINGS.values()):
    draw(axis)
figure.savefig(FIGURE_FOLDER / "method_schematics.png", dpi=200, bbox_inches="tight")
plt.close(figure)

for name, draw in DRAWINGS.items():
    figure, axis = plt.subplots(figsize=(13, 5))
    draw(axis)
    figure.savefig(FIGURE_FOLDER / f"method_schematic_{name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
print("saved to", FIGURE_FOLDER.resolve())
