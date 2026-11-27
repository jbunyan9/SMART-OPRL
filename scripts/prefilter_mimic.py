"""
prefilter_mimic.py -- SMART-OPRL helper (run LOCALLY only).

The full MIMIC-IV v3.1 tables (chartevents, labevents, emar, ...) are far too
large to load into memory on a laptop. This script makes a much smaller copy
of MIMIC-IV that contains ONLY patients with any diabetes diagnosis code,
keeping the exact same folder layout (hosp/, icu/) and column names. The
existing SMART-OPRL pipeline can then run on this smaller copy unchanged.

Diabetes pre-screen (deliberately broad; diabetes_filter.py still applies the
strict T2DM definitions afterwards):
    ICD-10: E08, E09, E10, E11, E13 (any sub-code)
    ICD-9 : 250.xx

All admissions of a retained patient are kept (needed for readmission labels).

Usage:
    python prefilter_mimic.py --src /path/to/mimiciv/3.1 --dst /path/to/mimiciv_t2d_subset

Data privacy: this script only reads and writes files on your own computer.
Do not upload the input or output folders to any online service.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd

CHUNK_ROWS = 2_000_000

# Tables filtered by subject_id (relative to the MIMIC-IV root, without extension)
SUBJECT_TABLES = [
    "hosp/patients", "hosp/admissions", "hosp/transfers", "hosp/diagnoses_icd",
    "hosp/procedures_icd", "hosp/prescriptions", "hosp/emar", "hosp/emar_detail",
    "hosp/labevents", "icu/icustays", "icu/chartevents",
]
# Dictionary tables copied as-is
DICT_TABLES = ["hosp/d_icd_diagnoses", "hosp/d_labitems"]

ICD10_DIABETES_PREFIXES = ("E08", "E09", "E10", "E11", "E13")
ICD9_DIABETES_PREFIX = "250"


def find_table(root: Path, rel: str) -> Path:
    for ext in (".csv.gz", ".csv"):
        p = root / f"{rel}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {rel}.csv(.gz) under {root}")


def diabetes_subject_ids(root: Path) -> set[int]:
    path = find_table(root, "hosp/diagnoses_icd")
    ids: set[int] = set()
    for chunk in pd.read_csv(path, usecols=["subject_id", "icd_code", "icd_version"],
                             dtype={"icd_code": str}, chunksize=CHUNK_ROWS):
        code = chunk["icd_code"].str.strip().str.upper()
        is_icd10 = (chunk["icd_version"] == 10) & code.str.startswith(ICD10_DIABETES_PREFIXES)
        is_icd9 = (chunk["icd_version"] == 9) & code.str.startswith(ICD9_DIABETES_PREFIX)
        ids.update(chunk.loc[is_icd10 | is_icd9, "subject_id"].astype(int).tolist())
    return ids


def filter_table(src: Path, dst: Path, keep_ids: set[int]) -> tuple[int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    n_in = n_out = 0
    first = True
    for chunk in pd.read_csv(src, chunksize=CHUNK_ROWS, low_memory=False):
        n_in += len(chunk)
        kept = chunk[chunk["subject_id"].isin(keep_ids)]
        n_out += len(kept)
        kept.to_csv(dst, mode="w" if first else "a", header=first, index=False)
        first = False
    return n_in, n_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Full MIMIC-IV root folder (contains hosp/ and icu/)")
    ap.add_argument("--dst", required=True, help="Output folder for the diabetes subset")
    args = ap.parse_args()
    src, dst = Path(args.src).expanduser(), Path(args.dst).expanduser()

    # Pre-flight: make sure every needed file exists BEFORE the long run.
    missing = []
    for rel in DICT_TABLES + SUBJECT_TABLES:
        try:
            find_table(src, rel)
        except FileNotFoundError:
            missing.append(rel)
    if missing:
        raise SystemExit(f"This MIMIC-IV copy is incomplete. Missing: {', '.join(missing)}\n"
                         f"Use a complete copy for --src (checked: {src})")

    t0 = time.time()
    print("Step 1/3: finding patients with any diabetes code ...")
    keep_ids = diabetes_subject_ids(src)
    print(f"  -> {len(keep_ids):,} patients kept")

    print("Step 2/3: copying dictionary tables ...")
    for rel in DICT_TABLES:
        s = find_table(src, rel)
        d = dst / f"{rel}.csv"
        d.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(s, low_memory=False).to_csv(d, index=False)
        print(f"  {rel}: copied")

    print("Step 3/3: filtering patient-level tables (chartevents/labevents take longest) ...")
    summary = []
    for rel in SUBJECT_TABLES:
        s = find_table(src, rel)
        t = time.time()
        n_in, n_out = filter_table(s, dst / f"{rel}.csv", keep_ids)
        summary.append((rel, n_in, n_out))
        print(f"  {rel}: {n_out:,} / {n_in:,} rows kept ({time.time() - t:.0f}s)")

    # Aggregate-only summary (row counts, no patient data) -- safe to share.
    pd.DataFrame(summary, columns=["table", "rows_full", "rows_kept"]).to_csv(
        dst / "prefilter_summary.csv", index=False)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Summary: {dst / 'prefilter_summary.csv'}")


if __name__ == "__main__":
    main()
