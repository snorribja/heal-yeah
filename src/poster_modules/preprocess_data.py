import re
from pathlib import Path
import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[2]


def get_days(title, days_in_file):
    if not pd.isna(days_in_file):
        return float(days_in_file)
    match = re.search(r"(\d+)\s*_?(?:2_)?\s*(?:dpa|dpi|dpw|DPA|DPI|d\b)", title)
    return float(match.group(1)) if match else np.nan


def get_phase(days):
    if days <= 3:
        return "early"
    if days <= 10:
        return "mid"
    if days <= 21:
        return "late"
    return "resolution"


def get_role(accession, title):
    if accession == "GSE153480":
        if "Sham" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating" if "_P1_" in title else "scarring"
    if accession == "GSE135985":
        if "Dmp1" in title or title.startswith(("E11", "E14", "P3")):
            return "exclude", None
        if "Uninjured" in title:
            return "baseline", "uninjured"
        if title.startswith("Non_Regen"):
            return "injured", "scarring"
        return "injured", "regenerating"
    if accession == "GSE143888":
        if "Unamputated" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE145980":
        if not title.startswith("wt"):
            return "exclude", None
        if "unjuried" in title or "uninjured" in title:
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE137971":
        if title.startswith("preinjury"):
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE306419":
        if title.startswith("Unwounded"):
            return "baseline", "uninjured"
        return "injured", "regenerating"
    if accession == "GSE155678":
        if "tdTomato-ve" in title:
            return "exclude", None
        if "Uninj" in title:
            return "baseline", "uninjured"
        if "Center" in title:
            return "injured", "regenerating"
        return "injured", "scarring"
    return "exclude", None


def get_digestion_hours(accession, title):
    if accession != "GSE135985":
        return np.nan
    match = re.search(r"(?<!\d)([14])\s*_?h(?:r|our)?s?(?![a-z])", title, flags=re.I)
    return float(match.group(1)) if match else np.nan


def make_design(accession, adata):
    samples = adata.obs.groupby("sample", observed=True)[["sample_title", "timepoint_days"]].first()
    rows = []
    for sample, (title, days_in_file) in samples.iterrows():
        title = str(title)
        days = get_days(title, days_in_file)
        role, outcome = get_role(accession, title)
        if role == "baseline":
            days, phase = 0.0, "uninjured"
        elif role == "injured":
            phase = get_phase(days)
            if phase == "resolution":
                role, outcome, phase = "exclude", None, None
        else:
            phase = None
        group = accession
        if accession == "GSE153480":
            group = accession + ("_P1" if "_P1_" in title else "_P8")
        rows.append(dict(accession=accession, species=adata.obs["species"].iloc[0],
                         tissue=adata.obs["tissue"].iloc[0], sample=sample, title=title, group=group,
                         role=role, outcome=outcome, days=days, phase=phase,
                         digestion_hours=get_digestion_hours(accession, title)))
    return pd.DataFrame(rows)
