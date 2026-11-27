"""
Phase 3 (merge_tables.py) for SMART-OPRL.

Builds a relational clinical dataset from the Phase 2 cleaned tables in
data/interim/. Tables in MIMIC-IV live at different natural grains
(patient, admission, ICU stay, diagnosis event, lab event, medication
event...). Joining all of them into a single flat table would multiply
every event-level row by the count of every other event-level table
sharing the same key -- a classic and serious correctness bug. Instead,
this module builds a small set of purpose-built joined views, each at an
explicit, documented grain, linked by subject_id / hadm_id / stay_id /
itemid as appropriate.

Outputs (data/processed/):
    - patient_admission_spine.csv   (grain: 1 row per hadm_id)
    - icustays_linked.csv           (grain: 1 row per stay_id)
    - diagnoses_labeled.csv         (grain: 1 row per diagnosis event)
    - procedures_labeled.csv        (grain: 1 row per procedure event)
    - labs_labeled.csv              (grain: 1 row per lab event)
    - medications_administered.csv  (grain: 1 row per emar_detail line)

Every merge is logged with: join type, row counts before/after, unmatched
counts, and a row-multiplication check. All of this is also written to
outputs/tables/stage3_merge_quality_report.csv.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)


@dataclass
class MergeReport:
    description: str
    join_type: str
    left_table: str
    right_table: str
    join_keys: list[str]
    n_rows_left: int
    n_rows_right: int
    n_rows_after: int
    n_left_unmatched: int
    n_right_unmatched: int
    row_multiplication_ratio: float
    multiplication_expected: bool
    notes: str = ""


_merge_reports: list[MergeReport] = []


def _load_interim(table_name: str, interim_dir: Path) -> pd.DataFrame:
    path = interim_dir / f"{table_name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot merge: cleaned table '{table_name}' not found at {path}. "
            f"Run `python -m src.data_preprocessing` (Phase 2) first."
        )
    return pd.read_csv(path, low_memory=False)


def _validated_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: list[str],
    how: str,
    description: str,
    left_name: str,
    right_name: str,
    multiplication_expected: bool = False,
    notes: str = "",
) -> pd.DataFrame:
    """Perform a merge while recording a full merge-quality report entry.

    multiplication_expected: set True when the join is *known* to be
    one-to-many for a documented clinical reason (e.g. one admission can
    have multiple ICU stays). When False, a row-count increase indicates
    an unintended fan-out and is logged as a warning for review.
    """
    n_left = len(left)
    n_right = len(right)

    merged = left.merge(right, on=on, how=how, indicator=True)

    n_after = len(merged)
    n_left_unmatched = int((merged["_merge"] == "left_only").sum())
    n_right_unmatched = int((merged["_merge"] == "right_only").sum())
    merged = merged.drop(columns=["_merge"])

    ratio = round(n_after / n_left, 3) if n_left > 0 else float("nan")

    if ratio > 1.0 and not multiplication_expected:
        logger.warning(
            "Merge '%s': row count grew %sx (%d -> %d) but multiplication was NOT expected. Review join keys.",
            description, ratio, n_left, n_after,
        )
    elif ratio > 1.0:
        logger.info(
            "Merge '%s': row count grew %sx (%d -> %d) as expected (%s).",
            description, ratio, n_left, n_after, notes,
        )
    else:
        logger.info("Merge '%s': %d -> %d rows (%s join on %s).", description, n_left, n_after, how, on)

    _merge_reports.append(MergeReport(
        description=description,
        join_type=how,
        left_table=left_name,
        right_table=right_name,
        join_keys=on,
        n_rows_left=n_left,
        n_rows_right=n_right,
        n_rows_after=n_after,
        n_left_unmatched=n_left_unmatched,
        n_right_unmatched=n_right_unmatched,
        row_multiplication_ratio=ratio,
        multiplication_expected=multiplication_expected,
        notes=notes,
    ))

    return merged


def build_patient_admission_spine(interim_dir: Path) -> pd.DataFrame:
    """Grain: 1 row per hadm_id. Every admission linked to its patient."""
    patients = _load_interim("patients", interim_dir)
    admissions = _load_interim("admissions", interim_dir)

    spine = _validated_merge(
        admissions, patients, on=["subject_id"], how="left",
        description="admissions <- patients",
        left_name="admissions", right_name="patients",
        multiplication_expected=False,
        notes="Every admission should match exactly one patient (1 subject_id -> many hadm_id, but each hadm_id has one subject_id).",
    )
    return spine


def build_icustays_linked(interim_dir: Path, spine: pd.DataFrame) -> pd.DataFrame:
    """Grain: 1 row per stay_id. ICU stays linked to their admission+patient context."""
    icustays = _load_interim("icustays", interim_dir)

    spine_cols = ["subject_id", "hadm_id", "gender", "anchor_age", "admittime", "dischtime", "admission_type", "hospital_expire_flag"]
    spine_subset = spine[[c for c in spine_cols if c in spine.columns]].drop_duplicates(subset=["hadm_id"])

    linked = _validated_merge(
        icustays, spine_subset, on=["subject_id", "hadm_id"], how="left",
        description="icustays <- patient_admission_spine",
        left_name="icustays", right_name="patient_admission_spine",
        multiplication_expected=True,
        notes="An admission may have more than one ICU stay (transfers between units); each icustays row stays 1:1 with stay_id, spine columns are broadcast.",
    )
    return linked


def build_diagnoses_labeled(interim_dir: Path) -> pd.DataFrame:
    """Grain: 1 row per diagnosis event, labeled with its ICD description."""
    diagnoses = _load_interim("diagnoses_icd", interim_dir)
    d_icd = _load_interim("d_icd_diagnoses", interim_dir)

    labeled = _validated_merge(
        diagnoses, d_icd, on=["icd_code", "icd_version"], how="left",
        description="diagnoses_icd <- d_icd_diagnoses",
        left_name="diagnoses_icd", right_name="d_icd_diagnoses",
        multiplication_expected=False,
        notes="d_icd_diagnoses is a lookup table keyed uniquely by (icd_code, icd_version); should be a clean 1:1 label attach.",
    )
    return labeled


def build_procedures_labeled(interim_dir: Path) -> pd.DataFrame:
    """Grain: 1 row per procedure event. No description lookup table
    (d_icd_procedures) is in scope for this pipeline; procedures are kept
    with their raw ICD code and chartdate."""
    return _load_interim("procedures_icd", interim_dir)


def build_labs_labeled(interim_dir: Path) -> pd.DataFrame:
    """Grain: 1 row per lab event, labeled with its item name/category."""
    labevents = _load_interim("labevents", interim_dir)
    d_labitems = _load_interim("d_labitems", interim_dir)

    labeled = _validated_merge(
        labevents, d_labitems, on=["itemid"], how="left",
        description="labevents <- d_labitems",
        left_name="labevents", right_name="d_labitems",
        multiplication_expected=False,
        notes="d_labitems is a lookup table keyed uniquely by itemid; should be a clean 1:1 label attach.",
    )
    return labeled


def build_medications_administered(interim_dir: Path) -> pd.DataFrame:
    """Grain: 1 row per emar_detail line (medication administration detail).

    emar_detail intentionally has multiple rows per emar_id by design
    (multi-part doses split across parent_field_ordinal); this is expected
    fan-out, not a merge bug, and is documented as such below.
    """
    emar = _load_interim("emar", interim_dir)
    emar_detail = _load_interim("emar_detail", interim_dir)

    merged = _validated_merge(
        emar_detail, emar, on=["subject_id", "emar_id"], how="left",
        description="emar_detail <- emar",
        left_name="emar_detail", right_name="emar",
        multiplication_expected=True,
        notes="emar_detail rows are already the finer grain (multiple detail lines per emar_id); each is enriched with its parent emar event's charttime/medication.",
    )
    return merged


def run_merge_pipeline(config: dict[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    """Run all Phase 3 merges and save each output table to data/processed/."""
    if config is None:
        config = load_config()

    interim_dir = resolve_path(config["data"]["interim_dir"])
    processed_dir = resolve_path(config["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    _merge_reports.clear()

    outputs: dict[str, pd.DataFrame] = {}

    logger.info("--- Building patient_admission_spine ---")
    outputs["patient_admission_spine"] = build_patient_admission_spine(interim_dir)

    logger.info("--- Building icustays_linked ---")
    outputs["icustays_linked"] = build_icustays_linked(interim_dir, outputs["patient_admission_spine"])

    logger.info("--- Building diagnoses_labeled ---")
    outputs["diagnoses_labeled"] = build_diagnoses_labeled(interim_dir)

    logger.info("--- Building procedures_labeled ---")
    outputs["procedures_labeled"] = build_procedures_labeled(interim_dir)

    logger.info("--- Building labs_labeled ---")
    outputs["labs_labeled"] = build_labs_labeled(interim_dir)

    logger.info("--- Building medications_administered ---")
    outputs["medications_administered"] = build_medications_administered(interim_dir)

    for name, df in outputs.items():
        out_path = processed_dir / f"{name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("Saved '%s' (%d rows, %d columns) to %s", name, len(df), df.shape[1], out_path)

    return outputs


def save_merge_quality_report(config: dict[str, Any] | None = None) -> Path:
    """Save the accumulated merge-quality report to outputs/tables."""
    if config is None:
        config = load_config()

    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "description": r.description,
            "join_type": r.join_type,
            "left_table": r.left_table,
            "right_table": r.right_table,
            "join_keys": ",".join(r.join_keys),
            "n_rows_left": r.n_rows_left,
            "n_rows_right": r.n_rows_right,
            "n_rows_after": r.n_rows_after,
            "n_left_unmatched": r.n_left_unmatched,
            "n_right_unmatched": r.n_right_unmatched,
            "row_multiplication_ratio": r.row_multiplication_ratio,
            "multiplication_expected": r.multiplication_expected,
            "notes": r.notes,
        }
        for r in _merge_reports
    ]
    df = pd.DataFrame(rows)
    path = tables_dir / "stage3_merge_quality_report.csv"
    df.to_csv(path, index=False)
    logger.info("Saved merge quality report to %s", path)
    return path


def main() -> None:
    cfg = load_config()
    run_merge_pipeline(cfg)
    save_merge_quality_report(cfg)


if __name__ == "__main__":
    main()
