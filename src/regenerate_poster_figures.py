from pathlib import Path
import sys

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

DATA = ROOT / "data/final_report/full_cohort"
FIGURES = HERE / "poster_figures/full_cohort"
FIGURES.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE / "poster_modules"))
import discover
import gene_programs
import injury_response
import preprocess_data
import scGen

MODELS = {"PCA": "PCA", "scGen": "scGen", "Discover": "DisCoVR"}
ARMS = ["zebrafish regenerating", "mouse regenerating", "mouse scarring"]
COLORS = ["#2a9d55", "#2f6fbf", "#c8632b"]
TISSUES = {"GSE145980": "heart", "GSE153480": "heart", "GSE137971": "fin",
           "GSE135985": "digit_tip", "GSE306419": "skin", "GSE155678": "skin"}


joint = ad.read_h5ad(DATA / "figure6_input.h5ad")
with np.load(DATA / "figure6_latents.npz") as saved:
    assert np.array_equal(saved["cell_id"], joint.obs_names)
    latents = {model: saved[model] for model in MODELS}
for model, width in zip(MODELS, [50, 100, 10]):
    assert latents[model].shape == (joint.n_obs, width) and np.isfinite(latents[model]).all()
obs = joint.obs.copy()
titles = pd.read_csv(FIGURES.parent / "sample_titles.csv").set_index("sample")
obs["sample_title"] = obs["sample"].map(titles.sample_title)
obs["tissue"] = obs.study.map(TISSUES)
obs["timepoint_days"] = np.nan
mouse_heart = obs.study.eq("GSE153480")
obs.loc[mouse_heart, "timepoint_days"] = obs.loc[mouse_heart, "sample_title"].str.extract(
    r"_(\d+)MI$", expand=False).astype(float)
assert obs.sample_title.notna().all()
design = pd.concat([preprocess_data.make_design(study, ad.AnnData(obs=part))
                    for study, part in obs.groupby("study", observed=True)]).set_index("sample")
assert design.index.is_unique and not design.role.eq("exclude").any()
for column in ["group", "outcome", "phase"]:
    obs[column] = obs["sample"].map(design[column])
assert np.array_equal(obs["injured"], obs["sample"].map(design.role).eq("injured"))
assert obs.loc[obs.injured, "phase"].isin(["early", "mid", "late"]).all()

activations = {model: scGen.activation_table(values, obs) for model, values in latents.items()}
tables = {}
for model, frame in activations.items():
    frame["arm"] = frame["species"] + " " + frame["outcome"]
    tables[model] = frame.groupby(["cell_type", "arm"]).activation.mean().unstack().reindex(columns=ARMS)
order = pd.concat([table / table.max().max() for table in tables.values()], axis=1).mean(axis=1)
order = order.sort_values(ascending=False).index
fig, axes = plt.subplots(1, 3, figsize=(10, 5.2), sharey=True, layout="constrained")
cmap = plt.get_cmap("Blues").copy()
cmap.set_bad("#eeeeee")
for ax, (model, label) in zip(axes, MODELS.items()):
    table = tables[model].reindex(order)
    scaled = table / table.max().max()
    im = ax.imshow(scaled, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (row, col), value in np.ndenumerate(table.to_numpy()):
        if np.isfinite(value):
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if scaled.iat[row, col] > 0.6 else "black")
    ax.set(xticks=range(3), xticklabels=["zebrafish\nregen.", "mouse\nregen.", "mouse\nscarring"],
           yticks=range(len(order)), yticklabels=[name.replace("_", " ") for name in order], title=label)
    ax.tick_params(axis="x", labelsize=8.5, length=0)
fig.colorbar(im, ax=axes, label="Activation scaled within model")
fig.savefig(FIGURES / "figure_4_activation.png", dpi=220)
plt.close(fig)

direction = injury_response.zebrafish_vs_mouse_direction(activations["Discover"])
assert np.isfinite(direction.iloc[:, 1:].to_numpy()).all()
fig, ax = plt.subplots(figsize=(8, 5.7))
x = np.arange(len(direction))
ax.bar(x - 0.2, direction.cosine_with_mouse_regenerating.abs(), width=0.4,
       color=COLORS[1], label=ARMS[1])
ax.bar(x + 0.2, direction.cosine_with_mouse_scarring.abs(), width=0.4,
       color=COLORS[2], label=ARMS[2])
ax.set(ylim=(0, 1), ylabel="absolute cosine similarity of injury shifts in z")
ax.set_xticks(x, direction.cell_type.str.replace("_", " "), rotation=45, ha="right", fontsize=8)
ax.set_title("DisCoVR: zebrafish injury shift vs\nmouse regenerating and scarring shifts (|cosine|)",
             loc="left", fontweight="bold", fontsize=9)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.43), ncol=2,
          title="zebrafish shift vs", fontsize=8, title_fontsize=8)
fig.savefig(FIGURES / "figure_5_shift_direction.png", dpi=220, bbox_inches="tight")
plt.close(fig)

umaps = DATA / "poster_umaps.npz"
if not umaps.exists():
    coords = {}
    for model, values in latents.items():
        graph = ad.AnnData(X=values)
        sc.pp.neighbors(graph, use_rep="X", transformer="sklearn", random_state=0)
        sc.tl.umap(graph, random_state=0)
        coords[model] = graph.obsm["X_umap"]
    pending = umaps.with_suffix(".partial.npz")
    np.savez_compressed(pending, cell_id=joint.obs_names.to_numpy(dtype=str), **coords)
    pending.replace(umaps)
with np.load(umaps) as saved:
    assert np.array_equal(saved["cell_id"], joint.obs_names)
    coords = {model: saved[model] for model in MODELS}
coordinates = obs[["species", "cell_type"]].copy()
for model, values in coords.items():
    coordinates[f"{model}_umap_1"] = values[:, 0]
    coordinates[f"{model}_umap_2"] = values[:, 1]
OTHER = "other"
cell_type = coordinates["cell_type"].astype(str)
coordinates["cell_type_plot"] = np.where(cell_type.str.contains("_only") | (cell_type == "unassigned"), OTHER, cell_type)
DISTINCT_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990",
                   "#9a6324", "#800000", "#808000", "#000075", "#ffe119", "#fabed4", "#aaffc3", "#dcbeff",
                   "#bfef45", "#ffd8b1"]
named_types = sorted(group for group in coordinates["cell_type_plot"].unique() if group != OTHER)
type_colors = dict(zip(named_types, DISTINCT_COLORS))
type_colors[OTHER] = "#cccccc"
species_colors = {"mouse": "#7a4fa3", "zebrafish": "#2a9d55"}
order = np.random.default_rng(0).permutation(len(coordinates))
shuffled = coordinates.iloc[order]

figure, axes = plt.subplots(2, 3, figsize=(12, 7.6), gridspec_kw=dict(wspace=0.05, hspace=0.12))
for column, model_name in enumerate(MODELS):
    for row, (color_column, colors) in enumerate([("species", species_colors), ("cell_type_plot", type_colors)]):
        axis = axes[row, column]
        for group, color in sorted(colors.items(), key=lambda pair: pair[0] != OTHER):
            cells = shuffled[shuffled[color_column].astype(str) == group]
            axis.scatter(cells[f"{model_name}_umap_1"], cells[f"{model_name}_umap_2"], s=1.5, color=color, alpha=0.8,
                         linewidth=0, label=group.replace("_", " "), rasterized=True)
        axis.set_xticks([])
        axis.set_yticks([])
        if row == 0:
            axis.set_title(MODELS[model_name], fontsize=10)
        if column == 0:
            axis.set_ylabel("colored by species" if row == 0 else "colored by cell type", fontsize=10)
        if column == len(MODELS) - 1:
            axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, markerscale=6, fontsize=8,
                        ncol=1 if row == 0 else 2)
figure.savefig(FIGURES / "figure_6_umaps.png", dpi=200, bbox_inches="tight")
plt.close(figure)

models = {}
for name, estimator in [("scGen", scGen.ScGen()), ("Discover", discover.Discover())]:
    path = DATA / f"poster_{name}.pt"
    if not path.exists():
        torch.save(estimator.fit(joint, seed=0), path)
    model = torch.load(path, weights_only=False, map_location="cpu")
    assert np.allclose(model.embed(joint), latents[name], rtol=1e-4, atol=1e-5), f"{name} refit differs from saved coordinates"
    models[name] = model

observed = joint.X
scgen, disco = models["scGen"], models["Discover"]
z, w = disco.encode_all(joint)
groups = activations["Discover"]
changes = {"observed": [], "scGen": [], "Discover": []}
for row in groups.itertuples(index=False):
    injured, control = gene_programs.group_masks(obs, row.study, row.outcome, row.phase, row.cell_type)
    base = gene_programs.sample_average
    control_samples = obs.loc[control, "sample"]
    changes["observed"].append(base(observed[injured].toarray(), obs.loc[injured, "sample"])
                               - base(observed[control].toarray(), control_samples))
    both = injured | control
    values = latents["scGen"]
    shift = scGen.injury_shift(values[both], obs[both])
    before = scgen.decode(values[control])
    after = scgen.decode(values[control] + shift)
    changes["scGen"].append((after - before).mean(axis=0))
    shift = scGen.injury_shift(z[both], obs[both])
    before = gene_programs.decode_discover(disco, z[control], w[control])
    after = gene_programs.decode_discover(disco, z[control] + shift, w[control])
    changes["Discover"].append((after - before).mean(axis=0))

sets = gene_programs.hallmark_sets()
scores = {}
for model, values in changes.items():
    table = gene_programs.set_scores(np.vstack(values), joint.var_names, sets)
    assert table.shape[1] >= 2 and np.isfinite(table.to_numpy()).all()
    table[["cell_type", "arm"]] = groups[["cell_type", "arm"]]
    scores[model] = table.groupby(["cell_type", "arm"]).mean()
rows = []
for key, observed_scores in scores["observed"].iterrows():
    scgen_rho, disco_rho = [spearmanr(observed_scores, scores[name].loc[key]).statistic
                            for name in ["scGen", "Discover"]]
    rows.append((*key, scgen_rho, disco_rho))
agreement = pd.DataFrame(rows, columns=["cell_type", "arm", "scGen", "DisCoVR"])
assert np.isfinite(agreement[["scGen", "DisCoVR"]].to_numpy()).all()
fig, ax = plt.subplots(figsize=(4.6, 4.4))
lower = min(0, float(agreement[["scGen", "DisCoVR"]].min().min()))
ax.plot([lower, 1], [lower, 1], color="#888888", linewidth=1, linestyle="--", zorder=1)
ax.fill_between([lower, 1], [lower, 1], [1, 1], color="#2f6fbf", alpha=0.06, zorder=0)
for arm, color in zip(ARMS, COLORS):
    rows = agreement[agreement["arm"] == arm]
    ax.scatter(rows["DisCoVR"], rows["scGen"], color=color, s=36,
               edgecolor="black", linewidth=0.4, zorder=3, label=arm)
ax.text(0.03, 0.42, "scGen closer", fontsize=9, va="top", color="#2f6fbf", transform=ax.transAxes)
ax.text(0.96, 0.04, "DisCoVR closer", fontsize=9, ha="right", va="bottom",
        color="#666666", transform=ax.transAxes)
ax.set(xlim=(lower, 1), ylim=(lower, 1), aspect="equal",
       xlabel="DisCoVR vs observed (Spearman)", ylabel="scGen vs observed (Spearman)")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8.5)
fig.savefig(FIGURES / "figure_7_decoded_gene_sets.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print(f"scGen closer in {(agreement.scGen > agreement.DisCoVR).sum()} of {len(agreement)} comparisons "
      f"across {len(scores['observed'].columns)} Hallmark sets.")
