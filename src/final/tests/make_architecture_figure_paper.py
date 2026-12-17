"""Paper Figure 1: the six models (scCODA, pPCA, scVI, scGen, DisCoVR, conformal autoencoder), one panel each.
Run from src/final/tests/. Writes figures/fig01_model_architectures_paper.png and .pdf.
scCODA, scGen and DisCoVR are drawn by make_architecture_icons.py; the other three follow modules/pca.py,
modules/integration.py (scVI) and modules/conformal_autoencoder.py."""
from pathlib import Path
import matplotlib.pyplot as plt
from make_architecture_icons import (draw_sccoda, draw_scgen, draw_discover, setup, box, trapezoid, arrow, INPUT_COLOR,
                                     ENCODER_COLOR, DECODER_COLOR, OUTPUT_COLOR, SHARED_COLOR, SPECIES_COLOR)

FIGURES = Path("../figures")
plt.rcParams.update({"pdf.fonttype": 42, "font.family": ["Arial", "DejaVu Sans"]})


def encode_decode(axis, encoder_text, decoder_text, output="$\\hat{x}$"):
    """x -> encoder -> z -> decoder -> output, in one row."""
    box(axis, 0.3, 1.5, 0.5, 1.5, INPUT_COLOR, "$x$")
    trapezoid(axis, 1.15, 2.0, 2.25, 1.5, 0.7, ENCODER_COLOR)
    box(axis, 2.4, 1.9, 0.7, 0.7, "white", "$z$", font_size=11)
    trapezoid(axis, 3.5, 4.35, 2.25, 0.7, 1.5, DECODER_COLOR)
    box(axis, 4.7, 1.5, 0.5, 1.5, OUTPUT_COLOR, output)
    for start, end in [(0.8, 1.15), (2.0, 2.4), (3.1, 3.5), (4.35, 4.7)]:
        arrow(axis, (start, 2.25), (end, 2.25))
    axis.text(1.57, 1.35, encoder_text, ha="center", va="top", fontsize=7.5)
    axis.text(3.92, 1.35, decoder_text, ha="center", va="top", fontsize=7.5)


def draw_discover_paper(axis):
    draw_discover(axis, show_adversary=False)


def draw_ppca(axis):
    setup(axis, "pPCA")
    encode_decode(axis, "linear", "linear, $W$")
    axis.text(2.75, 3.45, "$x = Wz + \\mu + $ noise", ha="center", va="center", fontsize=8.5)
    axis.text(2.75, 0.45, "no neural network", ha="center", va="center", fontsize=8.5)


def draw_scvi(axis):
    setup(axis, "scVI")
    encode_decode(axis, "encoder", "")
    axis.text(4.45, 1.2, "decoder", ha="left", va="center", fontsize=7.5)
    box(axis, 3.67, 0.35, 0.5, 0.5, "#e8def5", "$s$", font_size=9)
    arrow(axis, (3.92, 0.85), (3.92, 1.72))
    axis.text(4.3, 0.6, "study (batch)", ha="left", va="center", fontsize=8.5)
    axis.text(0.55, 1.25, "counts", ha="center", va="center", fontsize=7.5)
    axis.text(2.75, 3.45, "zero-inflated negative binomial", ha="center", va="center", fontsize=8.5)


def draw_conformal(axis):
    setup(axis, "Conformal autoencoder")
    box(axis, 0.0, 1.1, 0.5, 1.9, INPUT_COLOR, "$x$")
    trapezoid(axis, 0.85, 1.55, 2.05, 1.9, 1.5, ENCODER_COLOR)
    box(axis, 1.95, 2.35, 0.6, 0.6, SHARED_COLOR, "$z$", text_color="white", font_size=11)
    box(axis, 1.95, 1.15, 0.6, 0.6, SPECIES_COLOR, "$w$", text_color="white", font_size=11)
    trapezoid(axis, 3.1, 3.9, 2.05, 1.2, 1.7, DECODER_COLOR)
    box(axis, 4.25, 1.3, 0.5, 1.5, OUTPUT_COLOR, "$\\hat{x}$")
    arrow(axis, (0.5, 2.05), (0.85, 2.05))
    arrow(axis, (1.55, 2.5), (1.95, 2.65))
    arrow(axis, (1.55, 1.6), (1.95, 1.45))
    arrow(axis, (2.55, 2.6), (3.1, 2.4))
    arrow(axis, (2.55, 1.5), (3.1, 1.7))
    arrow(axis, (3.9, 2.05), (4.25, 2.05))
    axis.text(2.25, 2.05, "$\\perp$", ha="center", va="center", fontsize=11)
    axis.text(0.0, 3.45, "$\\perp$ orthogonal gradients", ha="left", va="center", fontsize=8.5)
    axis.text(0.0, 0.45, "$z$ shared, $w$ species", ha="left", va="center", fontsize=8.5)


figure, axes = plt.subplots(3, 2, figsize=(7.6, 8.6), gridspec_kw=dict(hspace=0.22, wspace=0.08))
for axis, draw, letter in zip(axes.flat, [draw_sccoda, draw_ppca, draw_scvi, draw_scgen, draw_discover_paper, draw_conformal], "ABCDEF"):
    draw(axis)
    axis.set_title(f"{letter}. {axis.get_title()}", fontsize=10.5, fontweight="bold")
for ending in ["png", "pdf"]:
    figure.savefig(FIGURES / f"fig01_model_architectures_paper.{ending}", dpi=300, bbox_inches="tight")
