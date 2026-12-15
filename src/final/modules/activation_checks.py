"""Two checks of how well each latent space measures activation after injury, on the final latents (no refit).

1. Negative control (noise floor). Within a study, two uninjured samples of the same cell type should differ only by
   animal-to-animal and library noise. Their "activation" is the noise floor. We compare it with the activation of
   one injured sample against one uninjured sample (the same size of comparison), per study and cell type.
   signal_to_noise = real activation / noise floor, and percent_above_noise = share of real pairs above the floor.

2. Split-half reproducibility. For every group (study, outcome, phase, cell type) with at least two injured and two
   uninjured samples, activation is computed twice from different animals: (injured 1 vs uninjured 1) and
   (injured 2 vs uninjured 2), and also with the uninjured samples swapped. The Spearman correlation between the two
   halves, over all groups, says how reproducible the model's activation is.

Activation is the same as scGen.activation_size: root mean square over dimensions of
(injured mean - uninjured mean) / uninjured cell SD. Each half needs MIN_CELLS cells in each sample.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import scGen

MIN_CELLS = 20


def pair_activation(latent, first_rows, second_rows):
    """Activation of sample 'first' against sample 'second' (second is the baseline whose SD is used)."""
    shift = latent[first_rows].mean(axis=0) - latent[second_rows].mean(axis=0)
    spread = np.maximum(latent[second_rows].std(axis=0), 1e-3)
    return scGen.activation_size(shift, spread)


def rows_by_sample(cells, mask):
    """Row numbers of each sample among the cells in mask, keeping samples with at least MIN_CELLS cells."""
    rows = {}
    for sample, indices in cells[mask].groupby("sample").indices.items():
        if len(indices) >= MIN_CELLS:
            rows[sample] = np.flatnonzero(mask)[indices]
    return rows


def noise_floor(latent, cells):
    """Real one-sample pairs vs uninjured-vs-uninjured pairs, per study group and cell type."""
    rows = []
    for (group, cell_type), part in cells.groupby(["group", "cell_type"]):
        if "_only_" in cell_type or "unassigned" in cell_type:
            continue
        in_part = cells.index.isin(part.index)
        uninjured = rows_by_sample(cells, in_part & ~cells["injured"].to_numpy())
        injured = rows_by_sample(cells, in_part & cells["injured"].to_numpy())
        if len(uninjured) < 2 or len(injured) == 0:
            continue
        null_values = [pair_activation(latent, uninjured[first], uninjured[second])
                       for first, second in itertools.permutations(uninjured, 2)]
        real_values = [pair_activation(latent, injured[first], uninjured[second])
                       for first in injured for second in uninjured]
        noise = float(np.mean(null_values))
        rows.append(dict(group=group, cell_type=cell_type, noise_floor=noise,
                         real_activation=float(np.median(real_values)),
                         signal_to_noise=float(np.median(real_values)) / noise,
                         percent_above_noise=100 * float(np.mean(np.array(real_values) > max(null_values))),
                         n_real_pairs=len(real_values)))
    return pd.DataFrame(rows)


def split_half(latent, cells):
    """Activation from two disjoint sets of animals, per group; returns one row per group and pairing."""
    rows = []
    for (group, outcome, phase, cell_type), part in cells[cells["injured"]].groupby(["group", "outcome", "phase", "cell_type"]):
        if "_only_" in cell_type or "unassigned" in cell_type:
            continue
        injured = rows_by_sample(cells, cells.index.isin(part.index))
        baseline = (cells["group"] == group) & (cells["cell_type"] == cell_type) & ~cells["injured"]
        uninjured = rows_by_sample(cells, baseline.to_numpy())
        if len(injured) < 2 or len(uninjured) < 2:
            continue
        injured_samples, uninjured_samples = sorted(injured)[:2], sorted(uninjured)[:2]
        for pairing, (first_baseline, second_baseline) in enumerate([uninjured_samples, uninjured_samples[::-1]]):
            rows.append(dict(group=group, outcome=outcome, phase=phase, cell_type=cell_type, pairing=pairing,
                             half_1=pair_activation(latent, injured[injured_samples[0]], uninjured[first_baseline]),
                             half_2=pair_activation(latent, injured[injured_samples[1]], uninjured[second_baseline])))
    return pd.DataFrame(rows)


def split_half_spearman(half_table):
    """Spearman between the halves, averaged over the two pairings."""
    return float(np.mean([spearmanr(table["half_1"], table["half_2"])[0] for _, table in half_table.groupby("pairing")]))


def bootstrap_interval(noise_table, half_table, repeats=1000, seed=0):
    """95% intervals from resampling groups (cell types within studies) with replacement."""
    random = np.random.default_rng(seed)
    groups = half_table[["group", "outcome", "phase", "cell_type"]].drop_duplicates().reset_index(drop=True)
    signal_to_noise, spearman = [], []
    for _ in range(repeats):
        chosen_noise = noise_table.sample(len(noise_table), replace=True, random_state=random.integers(1e9))
        signal_to_noise.append(chosen_noise["signal_to_noise"].median())
        chosen = groups.sample(len(groups), replace=True, random_state=random.integers(1e9)).reset_index(drop=True)
        chosen["copy"] = chosen.index
        spearman.append(split_half_spearman(chosen.merge(half_table, on=["group", "outcome", "phase", "cell_type"])))
    return np.percentile(signal_to_noise, [2.5, 97.5]), np.percentile(spearman, [2.5, 97.5])


def summary(model_name, noise_table, half_table):
    signal_to_noise_interval, spearman_interval = bootstrap_interval(noise_table, half_table)
    return dict(model=model_name,
                median_signal_to_noise=noise_table["signal_to_noise"].median(),
                signal_to_noise_low=signal_to_noise_interval[0], signal_to_noise_high=signal_to_noise_interval[1],
                percent_above_noise=noise_table["percent_above_noise"].mean(),
                split_half_spearman=split_half_spearman(half_table),
                split_half_low=spearman_interval[0], split_half_high=spearman_interval[1],
                n_noise_groups=len(noise_table), n_split_half_groups=half_table["pairing"].eq(0).sum())
