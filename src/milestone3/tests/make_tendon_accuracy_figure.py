"""Poster figure: how well the models trained on the 6 public studies predict healing vs scarring in the held-out
Huang lab tendon data. Made from the saved summary table outputs/draft/tendon/directions.csv (no per-cell data).

Each call is one tendon arm (injured sample against its own uninjured sample) and one cell type with enough cells.
The call is "healing" when the tendon injury shift is closer (by cosine) to the public mouse regenerating direction
than to the public mouse scarring direction. Truth: B6 neonatal heals, B6 adult scars (MRL is left out).

Panel A: accuracy per model, per-cell-type calls and the all-cells call, with 95% Wilson intervals and 50% chance.
Panel B: accuracy per cell type and model, over the tendon arms where that cell type had enough cells.
Run from src/milestone3/tests/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TABLE = Path("../outputs/draft/tendon/directions.csv")
FIGURE_FOLDER = Path("../outputs/report_figures")
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)

MODELS = ["scGen", "PCA", "Discover"]
MODEL_COLORS = {"PCA": "#c8632b", "scGen": "#2f6fbf", "Discover": "#2a9d55"}
ARMS = ["B6 neonatal 3 dpi", "B6 neonatal 14 dpi", "B6 adult 3 dpi", "B6 adult 14 dpi"]
TRUTH = {"regenerating": "healing", "scarring": "scarring"}
CORRECT_COLOR, WRONG_COLOR = "#7cc48a", "#e58a80"

plt.rcParams.update({"font.size": 18, "axes.titlesize": 21, "axes.labelsize": 19,
                     "xtick.labelsize": 16, "ytick.labelsize": 16})


def wilson_interval(correct, total, z=1.96):
    """95% Wilson score interval for a proportion (stays inside 0 to 1, works for small counts)."""
    if total == 0:
        return np.nan, np.nan
    share = correct / total
    centre = (share + z ** 2 / (2 * total)) / (1 + z ** 2 / total)
    half_width = z * np.sqrt(share * (1 - share) / total + z ** 2 / (4 * total ** 2)) / (1 + z ** 2 / total)
    return centre - half_width, centre + half_width


table = pd.read_csv(TABLE)
table = table[table["arm"].isin(ARMS) & table["regenerating_minus_scarring"].notna()].copy()
table["truth"] = table["expected"].map(TRUTH)
table["call"] = np.where(table["regenerating_minus_scarring"] > 0, "healing", "scarring")
table["correct"] = table["call"] == table["truth"]
table["level"] = np.where(table["cell_type"] == "all cells", "all cells", "per cell type")

rows = []
for model in MODELS:
    for level in ["per cell type", "all cells"]:
        calls = table[(table["model"] == model) & (table["level"] == level)]
        correct, total = int(calls["correct"].sum()), len(calls)
        lower, upper = wilson_interval(correct, total)
        rows.append(dict(model=model, level=level, correct=correct, total=total, accuracy=correct / total,
                         lower_95=lower, upper_95=upper,
                         healing_correct=int(calls.loc[calls["truth"] == "healing", "correct"].sum()),
                         healing_total=int((calls["truth"] == "healing").sum()),
                         scarring_correct=int(calls.loc[calls["truth"] == "scarring", "correct"].sum()),
                         scarring_total=int((calls["truth"] == "scarring").sum())))
accuracy = pd.DataFrame(rows)
accuracy.to_csv("../outputs/draft/tendon/prediction_accuracy.csv", index=False)
print(accuracy.round(2).to_string(index=False))

# ---------------- figure ----------------
cell_types = sorted(set(table["cell_type"]) - {"all cells"}) + ["all cells"]
per_cell_type = (table.groupby(["model", "cell_type"])
                 .agg(correct=("correct", "sum"), total=("correct", "size"),
                      healing_arms=("truth", lambda truth: int((truth == "healing").sum())),
                      scarring_arms=("truth", lambda truth: int((truth == "scarring").sum())))
                 .reset_index())
per_cell_type["accuracy"] = per_cell_type["correct"] / per_cell_type["total"]
per_cell_type.to_csv("../outputs/draft/tendon/prediction_accuracy_per_cell_type.csv", index=False)


def row_label(cell_type):
    """Cell type name, plus a note when it could only be tested in some arms."""
    tested = per_cell_type[per_cell_type["cell_type"] == cell_type].iloc[0]
    name = cell_type.replace("_", " ").capitalize() if cell_type != "all cells" else "All cells pooled"
    if tested["scarring_arms"] == 0:
        return name + "\n(neonatal arms only)"
    return name + f"\n({tested['healing_arms']} healing + {tested['scarring_arms']} scarring arms)"


figure = plt.figure(figsize=(20, 10))
grid = figure.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.55)

# A. accuracy bars
axis = figure.add_subplot(grid[0])
width = 0.36
positions = np.arange(len(MODELS))
for offset, level, hatch in [(-width / 2, "per cell type", None), (width / 2, "all cells", "//")]:
    subset = accuracy[accuracy["level"] == level].set_index("model").loc[MODELS]
    bars = axis.bar(positions + offset, 100 * subset["accuracy"], width, color=[MODEL_COLORS[m] for m in MODELS],
                    hatch=hatch, edgecolor="white", zorder=2)
    axis.errorbar(positions + offset, 100 * subset["accuracy"],
                  yerr=[100 * (subset["accuracy"] - subset["lower_95"]), 100 * (subset["upper_95"] - subset["accuracy"])],
                  fmt="none", ecolor="black", capsize=6, linewidth=1.5, zorder=3)
    for bar, (_, row) in zip(bars, subset.iterrows()):
        axis.text(bar.get_x() + bar.get_width() / 2, 3, f"{row['correct']}/{row['total']}",
                  ha="center", va="bottom", fontsize=15, color="white", fontweight="bold", zorder=4)
axis.axhline(50, color="black", linestyle="--", linewidth=1.5, zorder=3)
axis.text(-0.62, 51.5, "chance", ha="left", va="bottom", fontsize=15, style="italic", zorder=4)
axis.set_xticks(positions, MODELS)
axis.set_ylim(0, 105)
axis.set_ylabel("tendon calls correct (%)")
axis.set_title("A. Healing vs scarring accuracy", loc="left", fontweight="bold")
axis.spines[["top", "right"]].set_visible(False)
axis.grid(axis="y", color="#cccccc", linewidth=0.8, zorder=1)
axis.legend(handles=[Patch(facecolor="#888888", label="per cell type"),
                     Patch(facecolor="#888888", hatch="//", edgecolor="white", label="all cells pooled")],
            loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=16)

# B. accuracy per cell type (each cell type is called once per tendon arm it has enough cells in)
axis = figure.add_subplot(grid[1])
colour_map = matplotlib.colormaps["RdYlGn"]
for column, model in enumerate(MODELS):
    scores = per_cell_type[per_cell_type["model"] == model].set_index("cell_type")
    for row, cell_type in enumerate(cell_types):
        score = scores.loc[cell_type]
        axis.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, edgecolor="white", linewidth=3,
                                     facecolor=colour_map(0.15 + 0.7 * score["accuracy"])))
        axis.text(column, row, f"{100 * score['accuracy']:.0f}%\n{score['correct']}/{score['total']}",
                  ha="center", va="center", fontsize=17, fontweight="bold")
axis.axhline(len(cell_types) - 1.5, color="black", linewidth=2)
axis.set_xlim(-0.5, len(MODELS) - 0.5)
axis.set_ylim(len(cell_types) - 0.5, -0.5)
axis.set_xticks(range(len(MODELS)), MODELS)
axis.xaxis.tick_top()
axis.set_yticks(range(len(cell_types)), [row_label(cell_type) for cell_type in cell_types], fontsize=15)
axis.tick_params(length=0)
for side in axis.spines.values():
    side.set_visible(False)
axis.set_title("B. Accuracy per cell type (tendon arms correct)", loc="left", fontweight="bold", pad=40)
axis.legend(handles=[Patch(facecolor=colour_map(0.15), label="0%"), Patch(facecolor=colour_map(0.5), label="50% (chance)"),
                     Patch(facecolor=colour_map(0.85), label="100%")],
            loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=16)

figure.savefig(FIGURE_FOLDER / "tendon_prediction_accuracy.png", dpi=300, bbox_inches="tight")
print("saved", FIGURE_FOLDER / "tendon_prediction_accuracy.png")
