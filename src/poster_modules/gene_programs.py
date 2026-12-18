import json
import numpy as np
import pandas as pd
import preprocess_data

HALLMARK_LIBRARY = "MSigDB_Hallmark_2020"
HALLMARK_FILE = preprocess_data.REPOSITORY / "data" / "reference" / "hallmark_mouse.json"
MIN_GENES_PER_SET = 10


def hallmark_sets():
    if not HALLMARK_FILE.exists():
        import gseapy
        print("Downloading", HALLMARK_LIBRARY)
        sets = gseapy.get_library(name=HALLMARK_LIBRARY, organism="Mouse")
        HALLMARK_FILE.parent.mkdir(parents=True, exist_ok=True)
        HALLMARK_FILE.write_text(json.dumps(sets, indent=1))
    return json.loads(HALLMARK_FILE.read_text())


def set_scores(changes, genes, sets):
    gene_position = {gene.upper(): number for number, gene in enumerate(genes)}
    all_mean = changes.mean(axis=1)
    all_sd = changes.std(axis=1)
    scores = {}
    for set_name, set_genes in sets.items():
        positions = [gene_position[gene.upper()] for gene in set_genes if gene.upper() in gene_position]
        if len(positions) < MIN_GENES_PER_SET:
            continue
        scores[set_name] = (changes[:, positions].mean(axis=1) - all_mean) / (all_sd / np.sqrt(len(positions)))
    return pd.DataFrame(scores)


def group_masks(obs, study, outcome, phase, cell_type):
    injured_all = obs["injured"].astype(bool).to_numpy()
    injured = (injured_all & (obs["study"] == study).to_numpy() & (obs["outcome"] == outcome).to_numpy()
               & (obs["phase"] == phase).to_numpy() & (obs["cell_type"] == cell_type).to_numpy())
    groups = obs["group"][injured].unique()
    uninjured = (~injured_all & (obs["study"] == study).to_numpy() & (obs["cell_type"] == cell_type).to_numpy()
                 & obs["group"].isin(groups).to_numpy())
    return injured, uninjured


def sample_average(values, samples):
    return pd.DataFrame(values).groupby(np.asarray(samples)).mean().mean().to_numpy()


def decode_discover(model, shared, specific):
    return np.log1p(model.decode(shared, specific) * 1e4)
