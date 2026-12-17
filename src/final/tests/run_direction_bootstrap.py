"""How sure are we about the zebrafish vs mouse direction result? Bootstrap over animals, on the final latents.
Run from src/final/tests/ (about 15 minutes). Nothing is refit.

For each bootstrap round, the samples (animals) are drawn again with replacement, separately within each study group
and injured / uninjured status, so every group keeps the same number of samples. The activation table and the cosine
of the zebrafish injury shift with the mouse regenerating and mouse scarring shifts are then computed as before
(injury_response.zebrafish_vs_mouse_direction). A study group with only one sample in a status cannot vary, so the
intervals only reflect animal-to-animal variation where there is more than one animal.

Writes outputs/activation_all_cells/direction_bootstrap/:
    <model>_rounds.csv     cosines of every round
    direction_bootstrap.csv  observed cosine, 95% interval, and share of rounds where regenerating is closer
    direction_bootstrap.png  bars with 95% intervals
"""
import sys
sys.path.append("../modules")
sys.path.append("../modules/draft")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scGen
import injury_response
from run_activation_all_cells import LATENT_FOLDER, OUTPUT_FOLDER, Z_MODELS, load_cells

BOOTSTRAP_FOLDER = OUTPUT_FOLDER / "direction_bootstrap"
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEED = 0


def bootstrap(latent, cells, generator):
    rounds = []
    sample_rows = {sample: np.flatnonzero(rows_mask) for sample, rows_mask in
                   ((sample, (cells["sample"] == sample).to_numpy()) for sample in cells["sample"].unique())}
    for round_number in range(ROUNDS):
        rows, names = [], []
        for _, part in cells.groupby(["group", "injured"]):
            samples = part["sample"].unique()
            for draw_number, sample in enumerate(generator.choice(samples, size=len(samples), replace=True)):
                rows.append(sample_rows[sample])
                names += [f"{sample}_draw{draw_number}"] * len(sample_rows[sample])
        rows = np.concatenate(rows)
        round_cells = cells.iloc[rows].reset_index(drop=True)
        round_cells["sample"] = names
        activations = scGen.activation_table(latent[rows], round_cells)
        directions = injury_response.zebrafish_vs_mouse_direction(activations)
        rounds.append(directions.assign(round=round_number))
    return pd.concat(rounds, ignore_index=True)


def summarise(observed, rounds, model_name):
    rows = []
    for _, row in observed.iterrows():
        part = rounds[rounds["cell_type"] == row["cell_type"]]
        difference = part["cosine_with_mouse_regenerating"] - part["cosine_with_mouse_scarring"]
        rows.append(dict(model=model_name, cell_type=row["cell_type"],
                         regenerating=row["cosine_with_mouse_regenerating"],
                         regenerating_low=part["cosine_with_mouse_regenerating"].quantile(0.025),
                         regenerating_high=part["cosine_with_mouse_regenerating"].quantile(0.975),
                         scarring=row["cosine_with_mouse_scarring"],
                         scarring_low=part["cosine_with_mouse_scarring"].quantile(0.025),
                         scarring_high=part["cosine_with_mouse_scarring"].quantile(0.975),
                         difference=row["cosine_with_mouse_regenerating"] - row["cosine_with_mouse_scarring"],
                         difference_low=difference.quantile(0.025), difference_high=difference.quantile(0.975),
                         percent_regenerating_closer=100 * float((difference > 0).mean()),
                         n_rounds=len(part)))
    return pd.DataFrame(rows)


def plot(summary, file_path):
    models = list(summary["model"].unique())
    figure, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6), squeeze=False)
    for axis, model_name in zip(axes[0], models):
        part = summary[summary["model"] == model_name].sort_values("difference", ascending=False)
        x = np.arange(len(part))
        for offset, column, color, label in [(-0.2, "regenerating", "#2f6fbf", "mouse regenerating"),
                                             (0.2, "scarring", "#c8632b", "mouse scarring")]:
            values = part[column].to_numpy()
            axis.bar(x + offset, values, width=0.4, color=color, label=label)
            axis.errorbar(x + offset, values, yerr=[np.clip(values - part[f"{column}_low"], 0, None), np.clip(part[f"{column}_high"] - values, 0, None)],
                          fmt="none", color="black", capsize=2, linewidth=0.8)
        for position, percent in zip(x, part["percent_regenerating_closer"]):
            axis.text(position, 1.02, f"{percent:.0f}%", ha="center", va="bottom", fontsize=7.5)
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_ylim(-0.75, 1.12)
        axis.set_xticks(x, [name.replace("_", " ") for name in part["cell_type"]], rotation=40, ha="right",
                        rotation_mode="anchor", fontsize=8.5)
        axis.set_ylabel("cosine with zebrafish injury shift")
        axis.set_title(model_name, fontsize=9, loc="left")
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9,
                  title="zebrafish shift vs",
                  title_fontsize=9)
    figure.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run():
    BOOTSTRAP_FOLDER.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    summaries = []
    for model_name in Z_MODELS:
        latent = np.load(LATENT_FOLDER / f"{model_name}.npy")
        observed = injury_response.zebrafish_vs_mouse_direction(scGen.activation_table(latent, cells))
        rounds = bootstrap(latent, cells, np.random.default_rng(SEED))
        rounds.to_csv(BOOTSTRAP_FOLDER / f"{model_name}_rounds.csv", index=False)
        summaries.append(summarise(observed, rounds, model_name))
        print(model_name, "done", flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(BOOTSTRAP_FOLDER / "direction_bootstrap.csv", index=False)
    plot(summary, BOOTSTRAP_FOLDER / "direction_bootstrap.png")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    run()
