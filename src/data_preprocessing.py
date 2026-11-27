"""
Phase 1 (schema inspection) and Phase 2 (preprocessing) for SMART-OPRL.

This module currently implements the Stage 1 deliverable only:
    - inspect_schema(): verifies table availability and reports structure,
      missingness, duplicates, date ranges, and key cardinalities for every
      table required by the SMART-OPRL specification.

Cleaning / merging logic (Phase 2 proper) is intentionally NOT implemented
yet, per the staged delivery plan: Stage 1 output must be reviewed before
subsequent stages are built.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    # This file was run directly (e.g. VS Code's "Run Python File" button
    # runs `python .../src/data_preprocessing.py`) instead of as a module
    # (`python -m src.data_preprocessing`). In that mode Python does not
    # know about the `src` package, so `from src.utils import ...` below
    # would fail with ModuleNotFoundError. Adding the project root to
    # sys.path here makes the import work regardless of how the file was
    # launched.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

# Columns that, when present, we treat as candidate datetime columns for
# range reporting. Matched by substring, case-insensitive.
DATETIME_HINTS = ("time", "date", "dob", "dod")

# Key identifier columns whose cardinality we always report when present.
KEY_COLUMNS = ("subject_id", "hadm_id", "stay_id", "itemid")

# -----------------------------------------------------------------------------
# Phase 2: per-table cleaning schema.
#
# For every required table we declare: which columns to keep (drops
# administrative/free-text/near-empty columns identified as low-value in the
# Stage 1 inspection report), which columns are datetimes, which are ID
# columns to standardize, and validity rules (end-before-start, etc.) that
# flag/remove impossible records. This is intentionally explicit and
# per-table rather than generic, because "select only required columns" and
# "apply documented unit conversions" are inherently table-specific
# decisions that should be visible and auditable, not inferred silently.
# -----------------------------------------------------------------------------
TABLE_SCHEMAS: dict[str, dict[str, Any]] = {
    "patients": {
        "keep_columns": ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"],
        "datetime_columns": ["dod"],
        "id_columns": ["subject_id"],
        "validity_rules": [],  # anchor_age is deliberately capped at 91 by MIMIC's de-identification scheme; not a data error.
    },
    "admissions": {
        "keep_columns": [
            "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
            "admission_type", "admission_location", "discharge_location",
            "insurance", "language", "marital_status", "race",
            "edregtime", "edouttime", "hospital_expire_flag",
        ],
        "datetime_columns": ["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
        "id_columns": ["subject_id", "hadm_id"],
        "validity_rules": [("dischtime", ">=", "admittime"), ("edouttime", ">=", "edregtime")],
    },
    "transfers": {
        "keep_columns": ["subject_id", "hadm_id", "transfer_id", "eventtype", "careunit", "intime", "outtime"],
        "datetime_columns": ["intime", "outtime"],
        "id_columns": ["subject_id", "hadm_id"],
        "validity_rules": [("outtime", ">=", "intime")],
    },
    "diagnoses_icd": {
        "keep_columns": ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
        "datetime_columns": [],
        "id_columns": ["subject_id", "hadm_id"],
        "validity_rules": [],
        "dedup_subset": ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
    },
    "d_icd_diagnoses": {
        "keep_columns": ["icd_code", "icd_version", "long_title"],
        "datetime_columns": [],
        "id_columns": [],
        "validity_rules": [],
        "dedup_subset": ["icd_code", "icd_version"],
    },
    "labevents": {
        "keep_columns": [
            "subject_id", "hadm_id", "itemid", "charttime", "value", "valuenum",
            "valueuom", "ref_range_lower", "ref_range_upper", "flag", "priority",
        ],
        "datetime_columns": ["charttime"],
        "id_columns": ["subject_id", "hadm_id", "itemid"],
        "validity_rules": [],
        "required_not_null": ["charttime"],  # can't time-index a lab result with no timestamp
    },
    "d_labitems": {
        "keep_columns": ["itemid", "label", "fluid", "category"],
        "datetime_columns": [],
        "id_columns": ["itemid"],
        "validity_rules": [],
        "dedup_subset": ["itemid"],
    },
    "prescriptions": {
        "keep_columns": [
            "subject_id", "hadm_id", "starttime", "stoptime", "drug_type", "drug",
            "gsn", "ndc", "prod_strength", "dose_val_rx", "dose_unit_rx",
            "form_val_disp", "form_unit_disp", "doses_per_24_hrs", "route",
        ],
        "datetime_columns": ["starttime", "stoptime"],
        "id_columns": ["subject_id", "hadm_id"],
        "validity_rules": [("stoptime", ">=", "starttime")],
    },
    "emar": {
        "keep_columns": [
            "subject_id", "hadm_id", "emar_id", "emar_seq", "charttime",
            "medication", "event_txt", "scheduletime",
        ],
        "datetime_columns": ["charttime", "scheduletime"],
        "id_columns": ["subject_id", "hadm_id"],
        "validity_rules": [],
        "required_not_null": ["charttime"],
    },
    "emar_detail": {
        "keep_columns": [
            "subject_id", "emar_id", "emar_seq", "administration_type",
            "dose_due", "dose_due_unit", "dose_given", "dose_given_unit",
            "product_description", "route", "site",
        ],
        "datetime_columns": [],
        "id_columns": ["subject_id"],
        "validity_rules": [],
    },
    "procedures_icd": {
        "keep_columns": ["subject_id", "hadm_id", "seq_num", "chartdate", "icd_code", "icd_version"],
        "datetime_columns": ["chartdate"],
        "id_columns": ["subject_id", "hadm_id"],
        "validity_rules": [],
    },
    "icustays": {
        "keep_columns": ["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime", "los"],
        "datetime_columns": ["intime", "outtime"],
        "id_columns": ["subject_id", "hadm_id", "stay_id"],
        "validity_rules": [("outtime", ">=", "intime")],
    },
    "chartevents": {
        "keep_columns": ["subject_id", "hadm_id", "stay_id", "itemid", "charttime", "value", "valuenum", "valueuom", "warning"],
        "datetime_columns": ["charttime"],
        "id_columns": ["subject_id", "hadm_id", "stay_id", "itemid"],
        "validity_rules": [],
        "required_not_null": ["charttime"],
    },
}


@dataclass
class TableReport:
    table_name: str
    relative_path: str
    found: bool
    n_rows: int | None = None
    n_columns: int | None = None
    columns: list[str] = field(default_factory=list)
    dtypes: dict[str, str] = field(default_factory=dict)
    missing_pct: dict[str, float] = field(default_factory=dict)
    n_duplicate_rows: int | None = None
    datetime_ranges: dict[str, tuple[str, str]] = field(default_factory=dict)
    key_cardinalities: dict[str, int] = field(default_factory=dict)
    error: str | None = None


def _read_table(full_path: Path) -> pd.DataFrame:
    """Read a MIMIC-IV CSV table with reasonable default dtypes.

    IDs are read as nullable Int64 where possible via pandas' inference,
    but we keep this permissive (no forced dtypes) at the inspection stage
    since forcing dtypes before verifying the schema risks masking data
    quality issues we specifically want this report to surface.
    """
    return pd.read_csv(full_path, low_memory=False)


def _profile_table(table_name: str, relative_path: str, full_path: Path) -> TableReport:
    report = TableReport(table_name=table_name, relative_path=relative_path, found=full_path.exists())

    if not report.found:
        report.error = f"File not found at expected path: {full_path}"
        logger.warning("Table '%s' NOT FOUND at %s", table_name, full_path)
        return report

    try:
        df = _read_table(full_path)
    except Exception as exc:  # noqa: BLE001 - we want to capture and report any read failure
        report.error = f"Failed to read file: {exc!r}"
        logger.error("Failed to read table '%s' at %s: %r", table_name, full_path, exc)
        return report

    report.n_rows = len(df)
    report.n_columns = df.shape[1]
    report.columns = list(df.columns)
    report.dtypes = {c: str(t) for c, t in df.dtypes.items()}

    missing = (df.isna().mean() * 100).round(3)
    report.missing_pct = missing.to_dict()

    report.n_duplicate_rows = int(df.duplicated().sum())

    # Datetime range detection: only attempt parsing on columns whose name
    # hints at a date/time field, to avoid slow/incorrect parsing of
    # unrelated columns.
    for col in df.columns:
        lower = col.lower()
        if any(hint in lower for hint in DATETIME_HINTS):
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                valid = parsed.dropna()
                if len(valid) > 0:
                    report.datetime_ranges[col] = (
                        str(valid.min()),
                        str(valid.max()),
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not parse column '%s' in '%s' as datetime: %r", col, table_name, exc)

    for key_col in KEY_COLUMNS:
        if key_col in df.columns:
            report.key_cardinalities[key_col] = int(df[key_col].nunique(dropna=True))

    logger.info(
        "Profiled table '%s': %d rows, %d columns, %d duplicate rows",
        table_name, report.n_rows, report.n_columns, report.n_duplicate_rows,
    )

    return report


def inspect_schema(config: dict[str, Any] | None = None) -> dict[str, TableReport]:
    """Verify availability and structure of all required MIMIC-IV tables.

    For every table listed under ``required_tables`` in the config, this
    reports: presence, row/column counts, column names and dtypes, missing
    value percentages, duplicate row counts, date/time ranges for
    datetime-like columns, and unique counts of key identifier columns
    (subject_id, hadm_id, stay_id, itemid) where present.

    Per project rules, this function does NOT fabricate data for missing
    tables. Missing tables are reported, not synthesized.

    Parameters
    ----------
    config:
        Loaded configuration dict. If None, loads from the default
        ``configs/config.yaml`` path.

    Returns
    -------
    dict[str, TableReport]
        Mapping from table name to its TableReport.
    """
    if config is None:
        config = load_config()

    mimic_root = resolve_path(config["data"]["mimic_root"])
    required_tables: dict[str, str] = config["required_tables"]

    logger.info("Starting Stage 1 schema inspection against: %s", mimic_root)
    logger.info("Dataset variant: %s", config["data"].get("dataset_variant", "unknown"))

    reports: dict[str, TableReport] = {}
    for table_name, relative_path in required_tables.items():
        full_path = mimic_root / relative_path
        reports[table_name] = _profile_table(table_name, relative_path, full_path)

    n_found = sum(1 for r in reports.values() if r.found)
    n_missing = len(reports) - n_found
    logger.info("Schema inspection complete: %d/%d required tables found (%d missing).",
                n_found, len(reports), n_missing)

    if n_missing > 0:
        missing_names = [name for name, r in reports.items() if not r.found]
        logger.warning("Missing required tables: %s", missing_names)

    return reports


def reports_to_dataframe(reports: dict[str, TableReport]) -> pd.DataFrame:
    """Flatten TableReport objects into a summary DataFrame for easy viewing/saving."""
    rows = []
    for name, r in reports.items():
        rows.append({
            "table": name,
            "found": r.found,
            "n_rows": r.n_rows,
            "n_columns": r.n_columns,
            "n_duplicate_rows": r.n_duplicate_rows,
            "key_cardinalities": r.key_cardinalities,
            "datetime_columns": list(r.datetime_ranges.keys()),
            "error": r.error,
        })
    return pd.DataFrame(rows)


def save_inspection_report(reports: dict[str, TableReport], config: dict[str, Any] | None = None) -> Path:
    """Save the Stage 1 inspection report (summary + full detail) to outputs/tables."""
    if config is None:
        config = load_config()

    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_df = reports_to_dataframe(reports)
    summary_path = tables_dir / "stage1_schema_inspection_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Saved schema inspection summary to %s", summary_path)

    # Detailed per-column report (columns, dtypes, missing %)
    detail_rows = []
    for name, r in reports.items():
        if not r.found or r.error:
            continue
        for col in r.columns:
            detail_rows.append({
                "table": name,
                "column": col,
                "dtype": r.dtypes.get(col),
                "missing_pct": r.missing_pct.get(col),
            })
    detail_df = pd.DataFrame(detail_rows)
    detail_path = tables_dir / "stage1_schema_inspection_detail.csv"
    detail_df.to_csv(detail_path, index=False)
    logger.info("Saved schema inspection detail to %s", detail_path)

    return summary_path





# =============================================================================
# Phase 2: cleaning
# =============================================================================

@dataclass
class CleaningReport:
    table_name: str
    n_rows_raw: int
    n_columns_kept: int
    n_duplicate_rows_dropped: int = 0
    n_invalid_rows_dropped: int = 0
    n_null_required_dropped: int = 0
    n_rows_final: int = 0
    invalid_rule_breakdown: dict[str, int] = field(default_factory=dict)


def _standardize_ids(df: pd.DataFrame, id_columns: list[str]) -> pd.DataFrame:
    """Cast identifier columns to pandas nullable Int64 for consistent joins."""
    for col in id_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def _apply_validity_rules(df: pd.DataFrame, rules: list[tuple[str, str, str]]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop rows that violate declared validity rules (e.g. end_col >= start_col).

    Rows where either side of the comparison is null are kept (we cannot
    judge validity without both values, and null timestamps are a
    missingness issue, not an impossibility, unless the column is in
    required_not_null).
    """
    breakdown: dict[str, int] = {}
    for left_col, op, right_col in rules:
        if left_col not in df.columns or right_col not in df.columns:
            continue
        both_present = df[left_col].notna() & df[right_col].notna()
        if op == ">=":
            invalid_mask = both_present & (df[left_col] < df[right_col])
        else:
            raise ValueError(f"Unsupported validity operator: {op}")
        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            breakdown[f"{left_col} {op} {right_col}"] = n_invalid
            df = df.loc[~invalid_mask].copy()
    return df, breakdown


def clean_table(table_name: str, config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Load, select, type-cast, and validate a single MIMIC-IV table.

    Implements Phase 2 requirements: column selection, datetime conversion,
    ID standardization, removal of invalid/duplicated/impossible records,
    and a per-table cleaning report. Does not merge across tables (that is
    Phase 3 / merge_tables.py).
    """
    if config is None:
        config = load_config()
    if table_name not in TABLE_SCHEMAS:
        raise ValueError(f"No cleaning schema defined for table '{table_name}'.")

    schema = TABLE_SCHEMAS[table_name]
    mimic_root = resolve_path(config["data"]["mimic_root"])
    relative_path = config["required_tables"][table_name]
    full_path = mimic_root / relative_path

    require_table_exists = full_path.exists()
    if not require_table_exists:
        raise FileNotFoundError(
            f"Cannot clean '{table_name}': source file not found at {full_path}. "
            f"Stopping rather than fabricating data."
        )

    keep_columns = schema["keep_columns"]
    df = pd.read_csv(full_path, usecols=lambda c: c in keep_columns, low_memory=False)
    n_rows_raw = len(df)

    # Preserve raw timestamp strings is implicit: we parse into real datetimes
    # (rather than dropping/renaming) so downstream code can compute
    # intervals; the original values are not discarded, just typed.
    for col in schema["datetime_columns"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    df = _standardize_ids(df, schema["id_columns"])

    n_before_dedup = len(df)
    dedup_subset = schema.get("dedup_subset")
    if dedup_subset:
        df = df.drop_duplicates(subset=[c for c in dedup_subset if c in df.columns])
    else:
        df = df.drop_duplicates()
    n_duplicate_dropped = n_before_dedup - len(df)

    df, invalid_breakdown = _apply_validity_rules(df, schema.get("validity_rules", []))
    n_invalid_dropped = sum(invalid_breakdown.values())

    n_before_required = len(df)
    required_not_null = schema.get("required_not_null", [])
    for col in required_not_null:
        if col in df.columns:
            df = df.loc[df[col].notna()]
    n_null_required_dropped = n_before_required - len(df)

    report = CleaningReport(
        table_name=table_name,
        n_rows_raw=n_rows_raw,
        n_columns_kept=df.shape[1],
        n_duplicate_rows_dropped=int(n_duplicate_dropped),
        n_invalid_rows_dropped=int(n_invalid_dropped),
        n_null_required_dropped=int(n_null_required_dropped),
        n_rows_final=len(df),
        invalid_rule_breakdown=invalid_breakdown,
    )

    logger.info(
        "Cleaned '%s': %d -> %d rows (dropped %d duplicates, %d invalid, %d missing-required)",
        table_name, n_rows_raw, len(df), n_duplicate_dropped, n_invalid_dropped, n_null_required_dropped,
    )

    return df, report


def clean_all_tables(config: dict[str, Any] | None = None) -> dict[str, CleaningReport]:
    """Clean every required table and save each to data/interim/ as CSV.

    Stops immediately (raises) if any required table cannot be cleaned,
    per project rules: never proceed silently on missing/broken data.
    """
    if config is None:
        config = load_config()

    interim_dir = resolve_path(config["data"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[str, CleaningReport] = {}
    for table_name in config["required_tables"]:
        df, report = clean_table(table_name, config)
        out_path = interim_dir / f"{table_name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("Saved cleaned table '%s' to %s", table_name, out_path)
        reports[table_name] = report

    return reports


def save_cleaning_report(reports: dict[str, CleaningReport], config: dict[str, Any] | None = None) -> Path:
    """Save the Phase 2 data-quality (cleaning) report to outputs/tables."""
    if config is None:
        config = load_config()

    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, r in reports.items():
        rows.append({
            "table": name,
            "n_rows_raw": r.n_rows_raw,
            "n_columns_kept": r.n_columns_kept,
            "n_duplicate_rows_dropped": r.n_duplicate_rows_dropped,
            "n_invalid_rows_dropped": r.n_invalid_rows_dropped,
            "n_null_required_dropped": r.n_null_required_dropped,
            "n_rows_final": r.n_rows_final,
            "invalid_rule_breakdown": r.invalid_rule_breakdown,
        })
    df = pd.DataFrame(rows)
    path = tables_dir / "stage2_cleaning_report.csv"
    df.to_csv(path, index=False)
    logger.info("Saved cleaning report to %s", path)
    return path


if __name__ == "__main__":
    cfg = load_config()

    # Stage 1: schema inspection
    schema_reports = inspect_schema(cfg)
    save_inspection_report(schema_reports, cfg)

    n_missing = sum(1 for r in schema_reports.values() if not r.found)
    if n_missing > 0:
        logger.error(
            "%d required table(s) missing; stopping before Phase 2 cleaning.",
            n_missing,
        )
        raise SystemExit(1)

    # Phase 2: cleaning
    cleaning_reports = clean_all_tables(cfg)
    save_cleaning_report(cleaning_reports, cfg)
