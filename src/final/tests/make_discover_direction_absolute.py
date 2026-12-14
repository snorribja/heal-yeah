"""Redraw the Discover zebrafish-vs-mouse injury shift bars with absolute cosine similarity.

Reads the full-run table made by modules/draft/injury_response.py and saves a new figure next to
the original one (the original figure is not changed).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "outputs" / "draft_full" / "injury_response" / "Discover"
INPUT_TABLE = FOLDER / "zebrafish_vs_mouse_direction.csv"
OUTPUT_TABLE = FOLDER / "zebrafish_vs_mouse_direction_absolute.csv"
OUTPUT_FIGURE = FOLDER / "figures" / "zebrafish_vs_mouse_direction_absolute.png"

directions = pd.read_csv(INPUT_TABLE)
directions["absolute_cosine_with_mouse_regenerating"] = directions["cosine_with_mouse_regenerating"].abs()
directions["absolute_cosine_with_mouse_scarring"] = directions["cosine_with_mouse_scarring"].abs()
directions.to_csv(OUTPUT_TABLE, index=False)

# same layout as plot_direction in injury_response.py: narrow and tall, legend under the plot
figure, axis = plt.subplots(figsize=(0.7 * len(directions) + 1.5, 5))
x = np.arange(len(directions))
axis.bar(x - 0.2, directions["absolute_cosine_with_mouse_regenerating"], width=0.4, color="#2f6fbf", label="mouse regenerating")
axis.bar(x + 0.2, directions["absolute_cosine_with_mouse_scarring"], width=0.4, color="#c8632b", label="mouse scarring")
cell_type_labels = [cell_type.replace("_", " ") for cell_type in directions["cell_type"]]
axis.set_xticks(x, cell_type_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
axis.set_ylim(0, 1)
axis.set_ylabel("absolute cosine similarity of injury shifts in z")
axis.set_title("Discover z: zebrafish injury shift vs\nmouse regenerating and scarring shifts (|cosine|)",
               loc="left", fontweight="bold", fontsize=9)
figure.tight_layout()
figure.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9,
              title="zebrafish shift vs", title_fontsize=9)
figure.savefig(OUTPUT_FIGURE, dpi=200, bbox_inches="tight")
print("Saved to", OUTPUT_FIGURE)
