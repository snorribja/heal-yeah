import numpy as np
import pandas as pd


def average_direction(rows):
    return np.mean([shift / spread for shift, spread in zip(rows["shift"], rows["spread"])], axis=0)


def cosine(first, second):
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


def zebrafish_vs_mouse_direction(activations):
    rows = []
    for cell_type, group in activations.groupby("cell_type"):
        zebrafish = group[group["species"] == "zebrafish"]
        regenerating = group[(group["species"] == "mouse") & (group["outcome"] == "regenerating")]
        scarring = group[(group["species"] == "mouse") & (group["outcome"] == "scarring")]
        if len(zebrafish) == 0 or len(regenerating) == 0 or len(scarring) == 0:
            continue
        direction = average_direction(zebrafish)
        rows.append(dict(cell_type=cell_type,
                         cosine_with_mouse_regenerating=cosine(direction, average_direction(regenerating)),
                         cosine_with_mouse_scarring=cosine(direction, average_direction(scarring))))
    return pd.DataFrame(rows)
