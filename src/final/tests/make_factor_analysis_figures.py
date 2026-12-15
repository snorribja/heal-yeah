"""Factor analysis figures for the final models (all 128,824 cells, latents of 2026-12-14). Run from src/final/tests/.

Reads outputs/latent_comparison_all_cells/factor_analysis.csv (made by test_latent_comparison.ipynb) for panels A and B,
and the saved latents for panel C (per-dimension fit with factor_model.partition_per_dimension; about 1 minute).
Nothing is refit. Writes outputs/report_figures/factor_analysis_final_models/:
    factor_analysis_added.png         A. stacked "added" shares per model (sums to 1 with "not explained")
    factor_analysis_alone_unique.png  B. each factor alone vs its unique part, per model
    factor_analysis_per_dimension.png C. which factor drives each latent dimension (z and w blocks, first pPCA axes)
    per_dimension.csv
"""
import sys
sys.path.append("../modules")
sys.path.append("../modules/draft")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import preprocess_data
import factor_model
from run_activation_all_cells import LATENT_FOLDER, ALL_MODELS, load_cells

FACTOR_TABLE = preprocess_data.RESULTS_FOLDER / "latent_comparison_all_cells" / "factor_analysis.csv"
FIGURE_FOLDER = preprocess_data.RESULTS_FOLDER / "report_figures" / "factor_analysis_final_models"
PER_DIMENSION_MODELS = ["pPCA", "DisCoVR z", "DisCoVR w", "conformal AE z", "conformal AE w"]
PPCA_DIMENSIONS_SHOWN = 10
ORDER = factor_model.FACTORS + ["residual"]


def added_figure(table):
    tables = [table[table["model"] == model_name] for model_name in ALL_MODELS]
    figure = factor_model.plot_partition(tables, title="Where the variation in each final latent space comes from (all cells)")
    figure.savefig(FIGURE_FOLDER / "factor_analysis_added.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def alone_unique_figure(table):
    factors = factor_model.FACTORS
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, column, title in [(axes[0], "alone", "A. explained by the factor alone"),
                                (axes[1], "unique", "B. unique part (lost when only this factor is left out)")]:
        values = table.pivot(index="model", columns="factor", values=column).reindex(index=ALL_MODELS, columns=factors)
        values = values.clip(lower=0)
        image = axis.imshow(values.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=0.5, aspect="auto")
        for row in range(values.shape[0]):
            for position in range(values.shape[1]):
                value = values.iloc[row, position]
                axis.text(position, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                          color="white" if value > 0.3 else "black")
        axis.set_xticks(range(len(factors)), [factor_model.FACTOR_NAMES[factor].split(" (")[0] for factor in factors],
                        rotation=30, ha="right", fontsize=9)
        axis.set_title(title, fontsize=9.5, loc="left")
    axes[0].set_yticks(range(len(ALL_MODELS)), ALL_MODELS, fontsize=9)
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    colorbar.set_label("fraction of latent variance (colour capped at 0.5)", fontsize=8.5)
    figure.savefig(FIGURE_FOLDER / "factor_analysis_alone_unique.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def per_dimension_table(cells):
    tables = []
    for model_name in PER_DIMENSION_MODELS:
        latent = np.load(LATENT_FOLDER / f"{model_name}.npy").astype(np.float64)
        table = factor_model.partition_per_dimension(latent, cells).reset_index()
        tables.append(table.assign(model=model_name))
        print(model_name, "done")
    return pd.concat(tables, ignore_index=True)


def per_dimension_figure(table):
    widths = [PPCA_DIMENSIONS_SHOWN if model_name == "pPCA" else (table["model"] == model_name).sum()
              for model_name in PER_DIMENSION_MODELS]
    figure, axes = plt.subplots(1, len(PER_DIMENSION_MODELS), figsize=(15, 3.8), sharey=True,
                                gridspec_kw=dict(width_ratios=widths, wspace=0.08))
    for axis, model_name in zip(axes, PER_DIMENSION_MODELS):
        part = table[table["model"] == model_name].reset_index(drop=True)
        if model_name == "pPCA":
            part = part.sort_values("share_of_total_variance", ascending=False).head(PPCA_DIMENSIONS_SHOWN).reset_index(drop=True)
        bottom = np.zeros(len(part))
        for factor in ORDER:
            if factor not in part.columns:
                continue
            values = part[factor].clip(lower=0).to_numpy()
            axis.bar(range(len(part)), values, bottom=bottom, color=factor_model.FACTOR_COLORS[factor], width=0.8,
                     label=factor_model.FACTOR_NAMES[factor])
            bottom += values
        axis.set_xticks(range(len(part)), [str(number + 1) for number in range(len(part))], fontsize=7.5)
        title = f"{model_name}\n(top {PPCA_DIMENSIONS_SHOWN} of 50 axes)" if model_name == "pPCA" else f"{model_name}\n(all {len(part)} dimensions)"
        axis.set_title(title, fontsize=9.5)
        axis.set_xlabel("dimension", fontsize=8.5)
        axis.set_ylim(0, 1)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of the dimension's variance")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=len(labels), frameon=False, fontsize=8.5)
    figure.savefig(FIGURE_FOLDER / "factor_analysis_per_dimension.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(FACTOR_TABLE)
    added_figure(table)
    alone_unique_figure(table)
    per_dimension = per_dimension_table(load_cells())
    per_dimension.to_csv(FIGURE_FOLDER / "per_dimension.csv", index=False)
    per_dimension_figure(per_dimension)
    print("Saved to", FIGURE_FOLDER)
