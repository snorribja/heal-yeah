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


def cosine(first, second):
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


def arrow_score(arrow, references, cell_type, phase, method):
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


def normalised_injured_cells(latent, cell_info, groups):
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


def public_data():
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
    rows = []
    for model_name in MODELS:
        table = arrows[model_name]
        values, owners = normalised_injured_cells(latents[model_name], cell_info, table)
        group_outcome = table["outcome"].to_numpy()
        cell_type_groups = (table["cell_type"] != ALL_CELLS).to_numpy()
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


def tendon_calls(models, cell_info, public_latents, arrows):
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


def wilson_interval(correct, total, z=1.96):
    if total == 0:
        return np.nan, np.nan
    share = correct / total
    centre = (share + z ** 2 / (2 * total)) / (1 + z ** 2 / total)
    half_width = z * np.sqrt(share * (1 - share) / total + z ** 2 / (4 * total ** 2)) / (1 + z ** 2 / total)
    return centre - half_width, centre + half_width


def accuracy_table(calls, data_name):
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
