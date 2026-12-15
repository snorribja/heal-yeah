"""Which latent space measures activation best? Noise floor and split-half checks on the final all-cells latents.
Run from src/final/tests/ (about 1 minute). Writes outputs/activation_all_cells/checks/.
See modules/activation_checks.py for what the two checks mean.
"""
import sys
sys.path.append("../modules")
sys.path.append("../modules/draft")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import activation_checks
from run_activation_all_cells import LATENT_FOLDER, OUTPUT_FOLDER, MAIN_MODELS, load_cells

CHECK_FOLDER = OUTPUT_FOLDER / "checks"
MODEL_COLORS = {"pPCA": "#444444", "scVI": "#8e5ab5", "scGen": "#2f6fbf", "DisCoVR z": "#2a9d55", "conformal AE z": "#d08b2c"}


def plot_checks(results, noise_tables, file_path):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(wspace=0.35))
    names = list(results["model"])
    colors = [MODEL_COLORS[name] for name in names]

    axes[0].boxplot([noise_tables[name]["signal_to_noise"] for name in names], showfliers=False,
                    medianprops=dict(color="black"))
    for position, name in enumerate(names, start=1):
        values = noise_tables[name]["signal_to_noise"]
        jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(values))
        axes[0].scatter(position + jitter, values, s=10, color=MODEL_COLORS[name], alpha=0.6, linewidths=0)
    axes[0].set_yscale("log")
    axes[0].axhline(1, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(range(1, len(names) + 1), names, rotation=30, ha="right", fontsize=8.5)
    axes[0].set_title("A. Injury vs noise floor, log scale\n(real activation / uninjured-vs-uninjured)", fontsize=9.5)

    for axis, column, title in [(axes[1], "percent_above_noise", "B. % of injured-vs-uninjured pairs\nabove every noise pair"),
                                (axes[2], "split_half_spearman", "C. Split-half reproducibility\n(Spearman, different animals; 95% interval)")]:
        values = results[column].to_numpy()
        bars = axis.bar(names, values, color=colors)
        if column == "split_half_spearman":
            axis.errorbar(range(len(names)), values, yerr=[values - results["split_half_low"], results["split_half_high"] - values],
                          fmt="none", color="black", capsize=3, linewidth=1)
        for bar, value in zip(bars, values):
            # numbers sit inside the bars, near the bottom, so they never touch the error bars
            axis.text(bar.get_x() + bar.get_width() / 2, 0.03 * max(values), f"{value:.2f}" if value < 2 else f"{value:.0f}",
                      ha="center", va="bottom", fontsize=8.5, color="white", fontweight="bold")
        axis.set_ylim(0, max(values.max(), results["split_half_high"].max() if column == "split_half_spearman" else 0) * 1.12)
        axis.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8.5)
        axis.set_title(title, fontsize=9.5)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run():
    CHECK_FOLDER.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    results, noise_tables, half_tables = [], {}, []
    for model_name in MAIN_MODELS:
        latent = np.load(LATENT_FOLDER / f"{model_name}.npy").astype(np.float64)
        noise_tables[model_name] = activation_checks.noise_floor(latent, cells)
        half_table = activation_checks.split_half(latent, cells)
        results.append(activation_checks.summary(model_name, noise_tables[model_name], half_table))
        half_tables.append(half_table.assign(model=model_name))
    results = pd.DataFrame(results)
    results.to_csv(CHECK_FOLDER / "activation_checks_summary.csv", index=False)
    pd.concat([table.assign(model=name) for name, table in noise_tables.items()]).to_csv(CHECK_FOLDER / "noise_floor.csv", index=False)
    pd.concat(half_tables).to_csv(CHECK_FOLDER / "split_half.csv", index=False)
    plot_checks(results, noise_tables, CHECK_FOLDER / "activation_checks.png")
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
