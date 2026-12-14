"""Factor model: which experimental factors explain the variation in a model's latent space.

Each latent dimension d is written as a linear factor model with known factors (the experimental labels of the cell):

    z_d = intercept_d + sum over factors f of  B_fd * one_hot(f)  + noise_d

The factors are species, tissue, study, cell type, injury phase and outcome. The model is fit by least squares, and
the variance each factor explains is summed over the dimensions and divided by the total variance of the space.
This attributes the variation of every model (PCA, scGen, DisCoVR z and w) to the same factors on the same scale:

    table = factor_model.partition(latent, adata.obs)         # one row per factor
    per_dimension = factor_model.partition_per_dimension(latent, adata.obs)

Three numbers per factor:
    added   factors are added one at a time in FACTORS order; "added" is the extra variance explained when this factor
            joins the ones before it. The added values plus the residual sum to 1.
    alone   variance explained by this factor on its own.
    unique  variance lost when only this factor is left out of the full model. Near 0 when another factor already
            carries the same information (for example species once study is in the model, since every study is one species).
"""
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

FACTORS = ["species", "tissue", "study", "cell_type", "phase", "outcome"]
FACTOR_NAMES = {"species": "species", "tissue": "tissue", "study": "study", "cell_type": "cell type",
                "phase": "injury phase", "outcome": "outcome (regenerating / scarring)", "residual": "not explained"}
FACTOR_COLORS = {"species": "#2f6fbf", "tissue": "#8fb8e8", "study": "#c8632b", "cell_type": "#2a9d55",
                 "phase": "#b8336a", "outcome": "#e8a3c0", "residual": "#dddddd"}


def design_matrix(obs, factors):
    """Intercept plus one-hot columns (first level dropped) for each factor."""
    columns = [np.ones((len(obs), 1))]
    for factor in factors:
        dummies = pd.get_dummies(obs[factor].astype(str).fillna("missing"), drop_first=True)
        columns.append(dummies.to_numpy(dtype=np.float64))
    return torch.tensor(np.hstack(columns), dtype=torch.float64)


def residual_sum_of_squares(latent, obs, factors):
    """Residual sum of squares of every latent dimension after a least-squares fit on the factors."""
    design = design_matrix(obs, factors)
    coefficients = torch.linalg.lstsq(design, latent, driver="gelsd").solution
    return ((latent - design @ coefficients) ** 2).sum(dim=0)


def per_dimension_sums(latent, obs, factors=FACTORS):
    """Total, added, alone and unique sums of squares per dimension (dicts of tensors, one value per dimension)."""
    factors = [factor for factor in factors if obs[factor].astype(str).nunique() > 1]
    latent = torch.tensor(np.asarray(latent), dtype=torch.float64)
    latent = latent - latent.mean(dim=0)
    total = (latent ** 2).sum(dim=0)
    full = residual_sum_of_squares(latent, obs, factors)
    added, alone, unique = {}, {}, {}
    previous = total
    for number, factor in enumerate(factors):
        current = residual_sum_of_squares(latent, obs, factors[:number + 1])
        added[factor] = previous - current
        previous = current
        alone[factor] = total - residual_sum_of_squares(latent, obs, [factor])
        others = [other for other in factors if other != factor]
        unique[factor] = residual_sum_of_squares(latent, obs, others) - full
    return factors, total, full, added, alone, unique


def partition(latent, obs, factors=FACTORS, model_name=None):
    """One row per factor (plus "residual"): fraction of the whole latent space's variance."""
    factors, total, full, added, alone, unique = per_dimension_sums(latent, obs, factors)
    whole = float(total.sum())
    rows = [dict(factor=factor, added=float(added[factor].sum()) / whole, alone=float(alone[factor].sum()) / whole,
                 unique=float(unique[factor].sum()) / whole) for factor in factors]
    rows.append(dict(factor="residual", added=float(full.sum()) / whole, alone=np.nan, unique=np.nan))
    table = pd.DataFrame(rows)
    if model_name is not None:
        table.insert(0, "model", model_name)
    return table


def partition_per_dimension(latent, obs, factors=FACTORS):
    """Fraction of each dimension's own variance added by each factor (rows = dimensions)."""
    factors, total, full, added, alone, unique = per_dimension_sums(latent, obs, factors)
    table = pd.DataFrame({factor: (added[factor] / total).numpy() for factor in factors})
    table["residual"] = (full / total).numpy()
    table["share_of_total_variance"] = (total / total.sum()).numpy()
    table.index.name = "dimension"
    return table


def plot_partition(tables, file_path=None, title="Where the variation in each latent space comes from"):
    """Stacked bars, one per model, of the "added" fractions (tables = partition() outputs with a model column)."""
    combined = pd.concat(tables, ignore_index=True)
    wide = combined.pivot(index="model", columns="factor", values="added").fillna(0)
    wide = wide.loc[combined["model"].drop_duplicates()]
    order = [factor for factor in FACTORS + ["residual"] if factor in wide.columns]
    figure, axis = plt.subplots(figsize=(1.2 * len(wide) + 3.5, 4))
    bottom = np.zeros(len(wide))
    for factor in order:
        axis.bar(range(len(wide)), wide[factor], bottom=bottom, color=FACTOR_COLORS[factor],
                 label=FACTOR_NAMES[factor], width=0.7)
        bottom += wide[factor].to_numpy()
    axis.set_xticks(range(len(wide)), wide.index, rotation=30, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("fraction of latent variance")
    axis.set_title(title, loc="left", fontsize=10)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    figure.tight_layout()
    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file_path, dpi=200, bbox_inches="tight")
    return figure
