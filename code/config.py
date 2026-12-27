"""Paths for the reproducibility archive.

Every script imports its inputs and outputs from here, so the archive runs from a fresh
clone with no editing.  Nothing is absolute: ROOT is the repository root, one level above
this file's directory.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DATA = os.path.join(ROOT, "data")
EXTRACTS = os.path.join(DATA, "extracts")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "manuscript", "figures")
TABLES = os.path.join(ROOT, "manuscript", "tables")
CODE = HERE

# the assembled hourly dataset and its build report
ALIGNED = os.path.join(DATA, "elia_aligned_hourly.csv")
DATASET_REPORT = os.path.join(DATA, "dataset_report.json")

# downloaded source extracts
IMB = os.path.join(EXTRACTS, "imbprices.csv")
IMB_VAL = os.path.join(EXTRACTS, "imbprices_val.csv")
DA_PRICE = os.path.join(DATA, "da_entsoe_be.json")
CAPACITY = os.path.join(EXTRACTS, "capacity_monthly.csv")
CAPACITY_SPLIT = os.path.join(EXTRACTS, "capacity_wind_split_monthly.csv")

# the four raw quarter-hourly Elia measurement extracts, which are NOT redistributed:
# they must be re-downloaded from the Elia portal (see README, "What is not included")
RAW = os.path.join(DATA, "raw")


def raw(name):
    return os.path.join(RAW, name)


def result(name):
    return os.path.join(RESULTS, name)


def figure(name):
    return os.path.join(FIGURES, name)


def ensure_dirs():
    for d in (RESULTS, FIGURES, RAW):
        os.makedirs(d, exist_ok=True)


def validated(df):
    """Keep only the rows Elia marks Validated.

    Every row of both price extracts is Validated today, so this changes nothing in the
    results; it is here so that a preliminary row, if one ever appears in a fresh extract,
    cannot enter a settlement number silently.
    """
    if "qualitystatus" not in df.columns:
        return df
    keep = df["qualitystatus"].astype(str).str.strip().str.lower() == "validated"
    return df[keep].reset_index(drop=True)
