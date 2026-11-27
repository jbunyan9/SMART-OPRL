"""
Phase 4 (diabetes_filter.py) for SMART-OPRL.

Implements transparent Type 2 diabetes mellitus (T2DM) cohort selection
from MIMIC-IV diagnosis codes. Deliberately rule-based (ICD-9 5th-digit
convention + ICD-10 prefix rules from configs/diabetes_cohort_codes.yaml)
rather than a text/keyword match on diagnosis titles, because keyword
matching would incorrectly include patients whose only "diabetes" mention
is e.g. family history (ICD-9 V18.0) rather than a diagnosis in the
patient themselves.

Outputs:
    - data/processed/t2dm_cohort_patients.csv   (1 row per subject_id, cohort flags)
    - outputs/tables/stage4_diagnosis_classification.csv  (every unique ICD code found -> category, for audit)
    - outputs/tables/stage4_cohort_flow.csv      (inclusion/exclusion funnel per definition)
    - outputs/tables/stage4_unclassified_diabetes_mentions.csv  (rows mentioning "diabetes"
      in their title that the rule set did not classify -- flagged for manual review,
      never silently dropped or silently included)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def _load_code_rules(config: dict[str, Any]) -> dict[str, Any]:
    path = resolve_path("configs/diabetes_cohort_codes.yaml")
    if not path.exists():
        raise FileNotFoundError(
            f"Diabetes cohort code rules not found at {path}. "
            f"This file is required and must not be fabricated at runtime."
        )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _classify_code(icd_code: str, icd_version: int, rules: dict[str, Any]) -> str | None:
    """Classify a single (icd_code, icd_version) pair using the rule set.

    Returns a category string, or None if no rule matched (caller is
    responsible for flagging unmatched-but-diabetes-mentioning rows rather
    than silently ignoring them).
    """
    code = str(icd_code).strip().upper()
    rule_set = rules["icd9_rules"] if icd_version == 9 else rules["icd10_rules"] if icd_version == 10 else []

    for rule in rule_set:
        if "exact" in rule:
            if code in rule["exact"]:
                return rule["category"]
        elif "prefix" in rule:
            if not code.startswith(rule["prefix"]):
                continue
            if "fifth_digit_rules" in rule:
                if "length" in rule and len(code) != rule["length"]:
                    continue
                fifth_digit = code[-1] if len(code) >= 5 else None
                if fifth_digit in rule["fifth_digit_rules"]:
                    return rule["fifth_digit_rules"][fifth_digit]
            else:
                return rule["category"]
    return None


def classify_diagnoses(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Classify every diagnosis row into a diabetes-related category (or None).

    Loads data/processed/diagnoses_labeled.csv (produced by Phase 3
    merge_tables.py), which already carries the ICD long_title needed to
    detect unmatched-but-diabetes-mentioning rows.
    """
    if config is None:
        config = load_config()

    processed_dir = resolve_path(config["data"]["processed_dir"])
    diag_path = processed_dir / "diagnoses_labeled.csv"
    if not diag_path.exists():
        raise FileNotFoundError(
            f"'{diag_path}' not found. Run `python -m src.merge_tables` (Phase 3) first."
        )

    diagnoses = pd.read_csv(diag_path)
    rules = _load_code_rules(config)

    diagnoses["diabetes_category"] = diagnoses.apply(
        lambda row: _classify_code(row["icd_code"], row["icd_version"], rules), axis=1
    )

    mentions_diabetes = diagnoses["long_title"].str.contains("diabetes", case=False, na=False)
    unclassified_mask = mentions_diabetes & diagnoses["diabetes_category"].isna()
    diagnoses.loc[unclassified_mask, "diabetes_category"] = "unclassified_diabetes_mention"

    n_unclassified = int(unclassified_mask.sum())
    if n_unclassified > 0:
        logger.warning(
            "%d diagnosis row(s) mention 'diabetes' in their title but did not match any "
            "classification rule. Flagged as 'unclassified_diabetes_mention' for manual "
            "review rather than being silently included or excluded.",
            n_unclassified,
        )

    return diagnoses


def build_cohort(diagnoses: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Aggregate classified diagnosis rows to patient level and apply cohort definitions.

    Three cohort definitions are computed side by side (per-project
    requirement for a sensitivity-analysis option using alternative
    definitions), rather than picking one silently:

      definition_A_broad  : >=1 diagnosis row classified as 'type2', any admission.
      definition_B_strict : definition_A AND zero rows classified as 'type1'
                             (excludes patients with a possible type1/type2 coding conflict).
      definition_C_robust : >=2 DISTINCT diagnosis rows classified as 'type2'
                             (reduces sensitivity to a single miscoded entry).

    Family-history-only, gestational-only, secondary-only, and
    unclassified-mention-only patients are never included by any
    definition; a patient is only in-cohort via an explicit 'type2' row.
    """
    if config is None:
        config = load_config()
    rules = _load_code_rules(config)
    exclude_categories = set(rules["exclude_from_cohort_categories"])
    conflict_category = rules["conflict_category"]

    def agg(group: pd.DataFrame) -> pd.Series:
        cats = set(group["diabetes_category"].dropna())
        n_type2_rows = int((group["diabetes_category"] == "type2").sum())
        n_type2_distinct_admissions = int(
            group.loc[group["diabetes_category"] == "type2", "hadm_id"].nunique()
        )
        has_type2 = "type2" in cats
        has_conflict = conflict_category in cats
        only_excluded_categories = len(cats) > 0 and cats.issubset(exclude_categories)

        return pd.Series({
            "n_diabetes_related_rows": len(group),
            "n_type2_rows": n_type2_rows,
            "n_type2_distinct_admissions": n_type2_distinct_admissions,
            "has_type2": has_type2,
            "has_type1_conflict": has_conflict,
            "has_secondary": "secondary" in cats,
            "has_gestational": "gestational" in cats,
            "family_history_or_other_only": only_excluded_categories,
            "categories_present": ",".join(sorted(cats)),
        })

    diabetes_rows = diagnoses[diagnoses["diabetes_category"].notna()]
    patient_summary = diabetes_rows.groupby("subject_id").apply(agg, include_groups=False).reset_index()

    patient_summary["definition_A_broad"] = patient_summary["has_type2"]
    patient_summary["definition_B_strict"] = (
        patient_summary["has_type2"] & ~patient_summary["has_type1_conflict"]
    )
    patient_summary["definition_C_robust"] = patient_summary["n_type2_distinct_admissions"] >= 2

    return patient_summary


def save_cohort_flow(
    all_patients_count: int,
    diagnoses: pd.DataFrame,
    cohort: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> Path:
    """Save the inclusion/exclusion funnel as a report, per project requirements."""
    if config is None:
        config = load_config()

    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    n_any_diabetes_mention = diagnoses.loc[diagnoses["diabetes_category"].notna(), "subject_id"].nunique()
    n_family_history_or_other_only = int(cohort["family_history_or_other_only"].sum())

    rows = [
        {"step": "Total patients in dataset", "n_patients": all_patients_count},
        {"step": "Patients with >=1 diabetes-related diagnosis row (any category)", "n_patients": int(n_any_diabetes_mention)},
        {"step": "  of which: family-history/gestational/secondary/unclassified ONLY (excluded)", "n_patients": n_family_history_or_other_only},
        {"step": "Definition A (broad): >=1 type2-classified row", "n_patients": int(cohort["definition_A_broad"].sum())},
        {"step": "Definition B (strict): definition A AND no type1-classified row", "n_patients": int(cohort["definition_B_strict"].sum())},
        {"step": "Definition C (robust): >=2 distinct-admission type2-classified rows", "n_patients": int(cohort["definition_C_robust"].sum())},
    ]
    df = pd.DataFrame(rows)
    path = tables_dir / "stage4_cohort_flow.csv"
    df.to_csv(path, index=False)
    logger.info("Saved cohort flow report to %s", path)
    return path


def save_diagnosis_classification_audit(diagnoses: pd.DataFrame, config: dict[str, Any] | None = None) -> Path:
    """Save every unique (icd_code, icd_version, title) -> category mapping actually
    encountered in the data, so the classification rules are fully auditable."""
    if config is None:
        config = load_config()

    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    audit = (
        diagnoses.loc[diagnoses["diabetes_category"].notna(), ["icd_code", "icd_version", "long_title", "diabetes_category"]]
        .drop_duplicates()
        .sort_values(["icd_version", "icd_code"])
    )
    path = tables_dir / "stage4_diagnosis_classification.csv"
    audit.to_csv(path, index=False)
    logger.info("Saved diagnosis classification audit (%d unique codes) to %s", len(audit), path)
    return path


def save_unclassified_report(diagnoses: pd.DataFrame, config: dict[str, Any] | None = None) -> Path:
    if config is None:
        config = load_config()

    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    unclassified = diagnoses[diagnoses["diabetes_category"] == "unclassified_diabetes_mention"][
        ["subject_id", "hadm_id", "icd_code", "icd_version", "long_title"]
    ].drop_duplicates()
    path = tables_dir / "stage4_unclassified_diabetes_mentions.csv"
    unclassified.to_csv(path, index=False)
    if len(unclassified) > 0:
        logger.warning("Saved %d unclassified diabetes-mention row(s) for manual review to %s", len(unclassified), path)
    else:
        logger.info("No unclassified diabetes-mention rows found; saved empty report to %s", path)
    return path


def run_cohort_selection(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run the full Phase 4 pipeline and save the cohort patient file + reports."""
    if config is None:
        config = load_config()

    processed_dir = resolve_path(config["data"]["processed_dir"])
    interim_dir = resolve_path(config["data"]["interim_dir"])

    patients_path = interim_dir / "patients.csv"
    if not patients_path.exists():
        raise FileNotFoundError(f"'{patients_path}' not found. Run `python -m src.data_preprocessing` first.")
    all_patients_count = pd.read_csv(patients_path)["subject_id"].nunique()

    diagnoses = classify_diagnoses(config)
    cohort = build_cohort(diagnoses, config)

    out_path = processed_dir / "t2dm_cohort_patients.csv"
    cohort.to_csv(out_path, index=False)
    logger.info("Saved T2DM cohort patient file (%d candidate patients) to %s", len(cohort), out_path)

    save_diagnosis_classification_audit(diagnoses, config)
    save_unclassified_report(diagnoses, config)
    save_cohort_flow(all_patients_count, diagnoses, cohort, config)

    for defn in ["definition_A_broad", "definition_B_strict", "definition_C_robust"]:
        n = int(cohort[defn].sum())
        logger.info("Cohort size under %s: %d patients", defn, n)

    return cohort


def main() -> None:
    cfg = load_config()
    run_cohort_selection(cfg)


if __name__ == "__main__":
    main()
