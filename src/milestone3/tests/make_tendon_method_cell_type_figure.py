"""Poster figure: healing vs scarring accuracy per cell type, for each way of calling and each model, on the public
mouse studies (leave one study out) and on the held-out tendon data. Made from the saved call tables of
tendon_methods.py (outputs/draft/tendon/method_comparison_*_calls.csv). Each box: calls correct / calls made;
blank = that cell type could not be called that way. Run from src/milestone3/tests/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FOLDER = Path("../outputs/draft/tendon")
FIGURE_FOLDER = Path("../outputs/report_figures")
MODELS = ["scGen", "PCA", "Discover"]
METHODS = ["cosine difference", "difference axis", "cosine difference, phase matched",
           "difference axis, phase matched", "classifier"]
METHOD_LABELS = ["Cosine difference\n(original)", "Difference axis", "Cosine difference,\nphase matched",
                 "Difference axis,\nphase matched", "Cell classifier"]
PANELS = [("method_comparison_public_calls.csv", "A. Public mouse studies (leave one study out)"),
          ("method_comparison_tendon_calls.csv", "B. Held-out tendon (neonatal = healing, adult = scarring)")]
ALL_CELLS = "all cells"

plt.rcParams.update({"font.size": 16, "axes.titlesize": 21})
colour_map = matplotlib.colormaps["RdYlGn"]


def per_cell_type(calls):
    """Correct and total calls per cell type, method and model."""
    rows = []
    for (model, cell_type), group in calls.groupby(["model", "cell_type"]):
        for method in METHODS:
            made = group[group[method].notna()]
            correct = int(((made[method] > 0) == (made["truth"] == "regenerating")).sum())
            rows.append(dict(model=model, cell_type=cell_type, method=method, correct=correct, total=len(made)))
    return pd.DataFrame(rows)


tables = {file: per_cell_type(pd.read_csv(FOLDER / file)) for file, _ in PANELS}
pd.concat([table.assign(data=file.split("_")[2]) for file, table in tables.items()]).to_csv(
    FOLDER / "method_comparison_per_cell_type.csv", index=False)

heights = [table["cell_type"].nunique() for table in tables.values()]
figure, axes = plt.subplots(2, 1, figsize=(24, 0.85 * sum(heights) + 6), gridspec_kw=dict(height_ratios=heights))
for axis, (file, title) in zip(axes, PANELS):
    table = tables[file]
    cell_types = sorted(set(table["cell_type"]) - {ALL_CELLS}) + [ALL_CELLS]
    for method_number, method in enumerate(METHODS):
        for model_number, model in enumerate(MODELS):
            column = method_number * (len(MODELS) + 1) + model_number
            scores = table[(table["method"] == method) & (table["model"] == model)].set_index("cell_type")
            for row, cell_type in enumerate(cell_types):
                if cell_type not in scores.index or scores.loc[cell_type, "total"] == 0:
                    continue
                correct, total = scores.loc[cell_type, ["correct", "total"]]
                axis.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, edgecolor="white", linewidth=2,
                                             facecolor=colour_map(0.15 + 0.7 * correct / total)))
                axis.text(column, row, f"{correct}/{total}", ha="center", va="center", fontsize=13)
    axis.axhline(len(cell_types) - 1.5, color="black", linewidth=1.5)
    columns = [method_number * (len(MODELS) + 1) + model_number
               for method_number in range(len(METHODS)) for model_number in range(len(MODELS))]
    axis.set_xticks(columns, MODELS * len(METHODS), fontsize=13, rotation=90)
    for method_number, label in enumerate(METHOD_LABELS):
        axis.text(method_number * (len(MODELS) + 1) + 1, -0.75, label, ha="center", va="bottom", fontsize=15,
                  fontweight="bold")
    axis.set_xlim(-0.6, columns[-1] + 0.6)
    axis.set_ylim(len(cell_types) - 0.5, -0.5)
    axis.set_yticks(range(len(cell_types)), [name.replace("_", " ") for name in cell_types])
    axis.tick_params(length=0)
    for side in axis.spines.values():
        side.set_visible(False)
    axis.set_title(title, loc="left", fontweight="bold", pad=75)
figure.legend(handles=[Patch(facecolor=colour_map(0.15), label="0% correct"),
                       Patch(facecolor=colour_map(0.5), label="50% (chance)"),
                       Patch(facecolor=colour_map(0.85), label="100% correct")],
              loc="lower center", ncol=3, frameon=False, fontsize=16, bbox_to_anchor=(0.5, -0.03))
figure.tight_layout(rect=(0, 0.02, 1, 1), h_pad=4)
figure.savefig(FIGURE_FOLDER / "tendon_method_comparison_per_cell_type.png", dpi=300, bbox_inches="tight")
print("saved", FIGURE_FOLDER / "tendon_method_comparison_per_cell_type.png")
