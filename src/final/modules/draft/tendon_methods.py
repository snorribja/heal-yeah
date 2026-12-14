"""DRAFT: compare ways of calling healing vs scarring, first on the public mouse studies (leave one study out), then on
the held-out Huang lab tendon data (B6 neonatal = healing, B6 adult = scarring; MRL left out).

Every way uses the same models fitted on the 6 public studies (scGen, PCA, Discover; not refitted). An "arrow" is the
injury shift of one cell type (injured mean minus its own uninjured mean, in latent space), divided by the uninjured
cell-to-cell SD per dimension, as in tendon.py.

The ways compared:
    cosine difference      cos(arrow, average regenerating arrow) - cos(arrow, average scarring arrow)   (tendon.py)
    difference axis        cos(arrow, average regenerating arrow - average scarring arrow): ignores the injury
                           response that regenerating and scarring share
    ... phase matched      the same, but the public arrows only come from the same injury phase
                           (3 dpi = early, 14 dpi = late)
    classifier             logistic regression on single injured cells (latent minus own uninjured mean, divided by
                           the uninjured SD), trained on public regenerating vs scarring cells of all cell types;
                           a group is called healing when its cells' average probability is above 0.5
A call is "healing" when the score is above 0 (above 0.5 for the classifier).

Public check: each public mouse study is left out in turn; the reference arrows (or the classifier) come from the
other two mouse studies only, and every group (study, outcome, phase, cell type) of the left-out study is called.

Nothing per cell is written to disk. Results: outputs/draft/tendon/method_comparison*.csv
Usage:
    import tendon_methods
    result = tendon_methods.run()
"""
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import preprocess_data
import scGen
import injury_response
import tendon

MODELS = tendon.MODELS
ALL_CELLS = tendon.ALL_CELLS
TENDON_PHASE = {"B6 neonatal 3 dpi": "early", "B6 neonatal 14 dpi": "late",
                "B6 adult 3 dpi": "early", "B6 adult 14 dpi": "late"}
ARROW_METHODS = ["cosine difference", "difference axis", "cosine difference, phase matched",
                 "difference axis, phase matched"]
METHODS = ARROW_METHODS + ["classifier"]
OUTPUT_FOLDER = tendon.OUTPUT_FOLDER


# ---------------- arrows ----------------
def cosine(first, second):
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


def arrow_score(arrow, references, cell_type, phase, method):
    """Score of one arrow against the public reference arrows of the same cell type (NaN when a side is missing)."""
    chosen = references[references["cell_type"] == cell_type]
    if "phase matched" in method:
        chosen = chosen[chosen["phase"] == phase]
    regenerating = chosen[chosen["outcome"] == "regenerating"]
    scarring = chosen[chosen["outcome"] == "scarring"]
    if len(regenerating) == 0 or len(scarring) == 0:
        return np.nan
    regenerating_arrow = injury_response.average_direction(regenerating)
    scarring_arrow = injury_response.average_direction(scarring)
    if method.startswith("cosine difference"):
        return cosine(arrow, regenerating_arrow) - cosine(arrow, scarring_arrow)
    return cosine(arrow, regenerating_arrow - scarring_arrow)


# ---------------- classifier ----------------
def normalised_injured_cells(latent, cell_info, groups):
    """Per-cell latent minus the mean of its own uninjured cells, divided by their SD, for the injured cells of every
    group that has an arrow. groups has the columns study, outcome, phase, cell_type. Returns (values, group index)."""
    injured_all = cell_info["injured"].astype(bool).to_numpy()
    values, owners = [], []
    for number, group in enumerate(groups.itertuples()):
        pooled = group.cell_type == ALL_CELLS
        same_type = np.ones(len(cell_info), bool) if pooled else (cell_info["cell_type"] == group.cell_type).to_numpy()
        injured = (injured_all & (cell_info["study"] == group.study).to_numpy() & same_type
                   & (cell_info["outcome"] == group.outcome).to_numpy() & (cell_info["phase"] == group.phase).to_numpy())
        group_names = cell_info.loc[injured, "group"].unique()
        uninjured = (~injured_all & (cell_info["study"] == group.study).to_numpy() & same_type
                     & cell_info["group"].isin(group_names).to_numpy())
        baseline = latent[uninjured]
        spread = np.maximum(baseline.std(axis=0), 1e-3)
        values.append((latent[injured] - baseline.mean(axis=0)) / spread)
        owners.append(np.full(injured.sum(), number))
    return np.vstack(values), np.concatenate(owners)


def fit_classifier(values, outcomes, seed=0):
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    model.fit(values, (outcomes == "regenerating").astype(int))
    return model


# ---------------- public data ----------------
def public_data():
    """Public cells, their latents in every model, and the arrow tables (mouse only, with an "all cells" row)."""
    public = injury_response.load_cells(preprocess_data.ACCESSIONS)
    models = tendon.load_models()
    latents = injury_response.embed(models, public)
    mouse = (public.obs["species"] == "mouse").to_numpy()
    cell_info = public.obs[mouse].copy()
    arrows, mouse_latents = {}, {}
    for model_name in MODELS:
        mouse_latents[model_name] = latents[model_name][mouse]
        arrows[model_name] = pd.concat([
            scGen.activation_table(mouse_latents[model_name], cell_info),
            scGen.activation_table(mouse_latents[model_name], cell_info.assign(cell_type=ALL_CELLS))], ignore_index=True)
    return models, cell_info, mouse_latents, arrows


def public_check(cell_info, latents, arrows):
    """Leave one public mouse study out: call every group of the left-out study from the other studies."""
    rows = []
    for model_name in MODELS:
        table = arrows[model_name]
        values, owners = normalised_injured_cells(latents[model_name], cell_info, table)
        group_outcome = table["outcome"].to_numpy()
        cell_type_groups = (table["cell_type"] != ALL_CELLS).to_numpy()   # train on cell-type groups, not the pooled copy
        for study in table["study"].unique():
            held_out = table["study"] == study
            references = table[~held_out]
            train = ~held_out.to_numpy()[owners] & cell_type_groups[owners]
            classifier = fit_classifier(values[train], group_outcome[owners[train]])
            for index, group in table[held_out].iterrows():
                arrow = group["shift"] / group["spread"]
                result = dict(model=model_name, study=study, truth=group["outcome"], phase=group["phase"],
                              cell_type=group["cell_type"])
                for method in ARROW_METHODS:
                    result[method] = arrow_score(arrow, references, group["cell_type"], group["phase"], method)
                result["classifier"] = classifier.predict_proba(values[owners == index])[:, 1].mean() - 0.5
                rows.append(result)
    return pd.DataFrame(rows)


# ---------------- tendon ----------------
def tendon_calls(models, cell_info, public_latents, arrows):
    """Every way, applied to the tendon arms (the public reference uses all three mouse studies)."""
    data, _ = tendon.load_and_qc()
    data = data[data.obs["group"] != "MRL"].copy()
    tendon.label_cells(data)
    data, _ = tendon.to_matched_genes(data)
    tendon_latents = tendon.embed_tendon(models, data)
    tendon_arrows = tendon.tendon_activations(tendon_latents, data)
    info = data.obs.copy()
    info["study"] = "tendon"
    rows = []
    for model_name in MODELS:
        public_table = arrows[model_name]
        values, owners = normalised_injured_cells(public_latents[model_name], cell_info, public_table)
        train = (public_table["cell_type"] != ALL_CELLS).to_numpy()[owners]
        classifier = fit_classifier(values[train], public_table["outcome"].to_numpy()[owners[train]])
        table = tendon_arrows[model_name]
        table = table[table["arm"].isin(TENDON_PHASE)].reset_index(drop=True)
        groups = table.assign(study="tendon")[["study", "outcome", "phase", "cell_type"]]
        tendon_values, tendon_owners = normalised_injured_cells(tendon_latents[model_name], info, groups)
        for index, group in table.iterrows():
            arrow = group["shift"] / group["spread"]
            result = dict(model=model_name, arm=group["arm"], cell_type=group["cell_type"],
                          truth=tendon.EXPECTED[group["outcome"]], phase=TENDON_PHASE[group["arm"]])
            for method in ARROW_METHODS:
                result[method] = arrow_score(arrow, public_table, group["cell_type"], result["phase"], method)
            result["classifier"] = classifier.predict_proba(tendon_values[tendon_owners == index])[:, 1].mean() - 0.5
            rows.append(result)
    return pd.DataFrame(rows)


# ---------------- accuracy ----------------
def wilson_interval(correct, total, z=1.96):
    if total == 0:
        return np.nan, np.nan
    share = correct / total
    centre = (share + z ** 2 / (2 * total)) / (1 + z ** 2 / total)
    half_width = z * np.sqrt(share * (1 - share) / total + z ** 2 / (4 * total ** 2)) / (1 + z ** 2 / total)
    return centre - half_width, centre + half_width


def accuracy_table(calls, data_name):
    """Accuracy per model and way: per-cell-type calls and all-cells calls separately."""
    rows = []
    for model_name in MODELS:
        for method in METHODS:
            for level in ["per cell type", "all cells"]:
                chosen = calls[(calls["model"] == model_name) & calls[method].notna()]
                chosen = chosen[(chosen["cell_type"] == ALL_CELLS) == (level == "all cells")]
                correct = int(((chosen[method] > 0) == (chosen["truth"] == "regenerating")).sum())
                lower, upper = wilson_interval(correct, len(chosen))
                rows.append(dict(data=data_name, model=model_name, method=method, level=level, correct=correct,
                                 total=len(chosen), accuracy=correct / len(chosen) if len(chosen) else np.nan,
                                 lower_95=lower, upper_95=upper))
    return pd.DataFrame(rows)


def run():
    start = time.time()
    print("1. public data and models")
    models, cell_info, public_latents, arrows = public_data()
    print("\n2. public check (leave one mouse study out)")
    public_calls = public_check(cell_info, public_latents, arrows)
    print("\n3. tendon")
    tendon_table = tendon_calls(models, cell_info, public_latents, arrows)
    accuracy = pd.concat([accuracy_table(public_calls, "public (leave one study out)"),
                          accuracy_table(tendon_table, "tendon")], ignore_index=True)
    public_calls.to_csv(OUTPUT_FOLDER / "method_comparison_public_calls.csv", index=False)
    tendon_table.to_csv(OUTPUT_FOLDER / "method_comparison_tendon_calls.csv", index=False)
    accuracy.to_csv(OUTPUT_FOLDER / "method_comparison.csv", index=False)
    print(accuracy.round(2).to_string(index=False))
    print(f"\nDone in {(time.time() - start) / 60:.0f} min.")
    return dict(public_calls=public_calls, tendon_calls=tendon_table, accuracy=accuracy)
