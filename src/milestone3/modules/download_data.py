"""Step 0a: download the public datasets from GEO.

Downloads each study's GEO metadata and count files (never raw reads) into

    data/<species>_<tissue>_<GSE>/
        metadata/        GEO SOFT file
        <GSM>/           each sample's files
        <series files>   files shared by all samples, if any

and writes data/manifests/manifest_samples.csv (one row per sample: title, use, guessed
condition and time point) plus data/manifests/sample_annotations.csv, an editable copy of the
sample labels (rows you set checked=True are never changed).

Files that already exist are skipped, so running again only fetches what is missing.
This only needs to run once.

Usage:
    import download_data
    download_data.run()
"""
import re

import pandas as pd

import preprocess_data

# accession -> study information. exclude: samples whose "GSM title" matches are not used.
DATASETS = {
    "GSE145980": dict(species="zebrafish", tissue="heart", study="zf heart non-CM (WT + kit)",
                      outcome="regenerating", exclude=r" kit_"),
    "GSE137971": dict(species="zebrafish", tissue="fin", study="Hou et al. 2020", outcome="regenerating"),
    "GSE306419": dict(species="zebrafish", tissue="skin", study="Kucukaylak et al. 2025",
                      outcome="regenerating (scar-free)"),
    "GSE153480": dict(species="mouse", tissue="heart", study="Wang Z. et al. 2020",
                      outcome="P1 regenerates, P8 scars"),
    "GSE143888": dict(species="mouse", tissue="digit_tip", study="Johnson et al. 2020", outcome="regenerating"),
    "GSE135985": dict(species="mouse", tissue="digit_tip", study="Storer et al. 2020",
                      outcome="distal regenerates, proximal does not"),
    "GSE155678": dict(species="mouse", tissue="skin", study="Abbasi et al. 2020",
                      outcome="wound centre regenerates, periphery scars", exclude=r"^GSM(2910|3187)\d+ "),
}

DATA_FOLDER = preprocess_data.REPOSITORY / "data"
MANIFEST_FOLDER = DATA_FOLDER / "manifests"
RAW_READS = re.compile(r"\.(bam|bai|fastq|fq|sra)(\.gz)?$", re.I)


def study_folder(accession):
    info = DATASETS[accession]
    return DATA_FOLDER / f"{info['species']}_{info['tissue']}_{accession}"


def guess_labels(text):
    """Guess (condition, time point) from a sample's GEO description; check them in sample_annotations.csv."""
    uninjured = re.search(r"(?<![a-z])(uninjur\w*|unwounded|unamputated|sham|control|intact)(?![a-z])"
                          r"|(?<![\d.])0\s*dp[aiw]\b|\bUA_", text, re.I)
    injured = re.search(r"(?<![a-z])MI(?![a-z])|infarct|amput|blastema|wound|injur|\d+\s*dp[aiw]|\bLW[CP]|\bSW\b|\bD\d+_",
                        text, re.I)
    condition = "uninjured" if uninjured else ("injured" if injured else "")
    match = re.search(r"(\d+(?:\.\d+)?)\s*(dpa|dpi|dpw)\b|\bday\s*(\d+)\b|(\d+)\s*days?\b|\bD(\d+)_", text, re.I)
    if match and match.group(1):
        time_point = match.group(1) + match.group(2).lower()
    elif match:
        time_point = (match.group(3) or match.group(4) or match.group(5)) + "d"
    else:
        time_point = "0" if condition == "uninjured" else ""
    return condition, time_point


def download(url, destination, downloaded):
    """Download a file over HTTPS unless it is already there."""
    from GEOparse.utils import download_from_url
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    download_from_url(url.replace("ftp://", "https://"), str(destination), silent=True)
    downloaded.append(destination.name)


def run(accessions=list(DATASETS)):
    import GEOparse

    rows, downloaded = [], []
    for accession in accessions:
        info = DATASETS[accession]
        folder = study_folder(accession)
        (folder / "metadata").mkdir(parents=True, exist_ok=True)
        series = GEOparse.get_GEO(geo=accession, destdir=str(folder / "metadata"), silent=True)
        print(f"{accession}: {len(series.gsms)} samples on GEO")

        # files shared by all samples (not the RAW.tar bundle, which repeats the per-sample files)
        for url in series.metadata.get("supplementary_file", []):
            name = url.rsplit("/", 1)[-1]
            if url != "NONE" and not name.endswith("_RAW.tar") and not RAW_READS.search(name):
                download(url, folder / name, downloaded)

        for sample_id, sample in series.gsms.items():
            metadata = {key: "; ".join(values) for key, values in sample.metadata.items()}
            title = metadata.get("title", "")
            is_atac = "ATAC" in metadata.get("library_strategy", "").upper()
            excluded = bool(info.get("exclude")) and bool(re.search(info["exclude"], f"{sample_id} {title} ", re.I))
            use = not excluded and not is_atac
            text = " | ".join(metadata.get(key, "") for key in ["title", "source_name_ch1", "characteristics_ch1"])
            condition, time_point = guess_labels(text)
            rows.append(dict(accession=accession, species=info["species"], tissue=info["tissue"],
                             sample_id=sample_id, title=title, use=use, condition_guess=condition,
                             timepoint_guess=time_point, library_strategy=metadata.get("library_strategy", ""),
                             characteristics_ch1=metadata.get("characteristics_ch1", "")))
            if not use:
                continue
            for key, urls in sample.metadata.items():
                if not key.startswith("supplementary_file"):
                    continue
                for url in urls:
                    name = url.rsplit("/", 1)[-1]
                    if url != "NONE" and not RAW_READS.search(name):
                        download(url, folder / sample_id / name, downloaded)
    print("downloaded:", downloaded or "nothing new")

    # manifests
    MANIFEST_FOLDER.mkdir(parents=True, exist_ok=True)
    samples = pd.DataFrame(rows)
    samples.to_csv(MANIFEST_FOLDER / "manifest_samples.csv", index=False)

    # editable labels: only add rows for new samples, never change existing ones
    annotation_file = MANIFEST_FOLDER / "sample_annotations.csv"
    new = samples[["accession", "species", "tissue", "sample_id", "title", "use", "condition_guess", "timepoint_guess"]]
    new = new.rename(columns={"condition_guess": "condition", "timepoint_guess": "timepoint"}).assign(checked=False, comment="")
    if annotation_file.exists():
        old = pd.read_csv(annotation_file, dtype=str, keep_default_na=False)
        is_new = ~(new["accession"] + "|" + new["sample_id"]).isin(old["accession"] + "|" + old["sample_id"])
        new = pd.concat([old, new[is_new].astype(str)], ignore_index=True)
    new.to_csv(annotation_file, index=False)
    print("Saved manifests to", MANIFEST_FOLDER)
    return samples
