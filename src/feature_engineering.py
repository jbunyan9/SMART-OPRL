"""
Phase 5 (feature_engineering.py) for SMART-OPRL.

Builds clinically interpretable, admission-level features for every
admission ("decision point") belonging to the T2DM cohort identified in
Phase 4. Every feature is constructed ONLY from information available
strictly BEFORE that admission's admittime (with the sole exception of the
admission's own intake fields -- admission_type, insurance, etc. -- which
are legitimately known at the moment of the decision, not future/outcome
information). This is the leakage-safety property required by the
project's problem statement.

Feature groups implemented (grounded in itemids/drug names verified to
actually exist in the demo dataset, not assumed):
    - Demographics                  (patients)
    - Admission context             (admissions, known at intake)
    - Prior utilization history     (patient_admission_spine, icustays_linked)
    - Prior diagnosis / comorbidity (diagnoses_labeled, reusing Stage 4's
                                      classification rules for consistency)
    - Laboratory features           (labs_labeled: glucose, HbA1c, renal,
                                      electrolytes, hematology)
    - Vital sign features           (chartevents: HR, BP, RR, temp, SpO2,
                                      fingerstick glucose)
    - Medication exposure           (prescriptions: insulin, metformin,
                                      other oral antidiabetics)
    - Procedure history             (procedures_labeled)

For every "last value" feature, a matching "<feature>_missing" indicator
and, where applicable, an "hours_since_<feature>" recency feature are
produced, per the explicit missingness / time-since-observation
requirements in the project specification.

Outputs:
    - data/processed/feature_table.csv              (1 row per admission/decision point)
    - outputs/tables/stage5_feature_dictionary.csv   (source table/column, time window,
                                                       justification, observed-vs-derived
                                                       for every engineered feature)
    - outputs/tables/stage5_feature_missingness.csv  (missingness % per feature, for review)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path
from src.diabetes_filter import _load_code_rules, _classify_code

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Lookback windows (design constants, documented here rather than in an
# external config to keep this module self-contained; adjust if moving to
# the full MIMIC-IV v3.1 release changes what's clinically appropriate).
# -----------------------------------------------------------------------------
ACUTE_LAB_WINDOW_HOURS = 72       # glucose, electrolytes, renal function: recent = clinically relevant
CHRONIC_LAB_WINDOW_DAYS = 400     # HbA1c: checked infrequently, look back ~13 months
VITAL_WINDOW_HOURS = 72
PRIOR_ADMISSION_LOOKBACK_DAYS = 730  # 2 years, for utilization history counts

# Lab items verified present in the demo dataset (itemid -> feature name)
LAB_ITEMS = {
    50931: "glucose_serum",
    50852: "hba1c",
    50912: "creatinine",
    51006: "urea_nitrogen",
    50971: "potassium",
    50983: "sodium",
    51222: "hemoglobin",
    51221: "hematocrit",
    51301: "wbc",
}
CHRONIC_LABS = {"hba1c"}

# Which Stage-4 cohort definition defines the index admissions. Set via
# `cohort_definition:` in configs/config.yaml (default keeps demo behaviour).
COHORT_DEFINITION = "definition_A_broad"  # uses CHRONIC_LAB_WINDOW_DAYS instead of the acute window

# Vital-sign / chartevents items verified present in the demo dataset
VITAL_ITEMS = {
    220045: "heart_rate",
    220179: "nibp_systolic",
    220180: "nibp_diastolic",
    220210: "resp_rate",
    223761: "temperature_f",
    220277: "spo2",
    225664: "glucose_fingerstick",
}

# Medication keyword rules verified against actual drug names in this dataset.
# NOTE: "Insulin (Regular) for Hyperkalemia" is insulin given to treat high
# potassium, NOT for diabetes management -- explicitly excluded below to
# avoid a false medication-exposure signal (the same kind of trap as the
# V18.0 "family history" ICD code handled in Stage 4).
MEDICATION_RULES = {
    "on_insulin_prior": {
        "include_kw": ["insulin"],
        "exclude_kw": ["hyperkalemia"],
    },
    "on_metformin_prior": {
        "include_kw": ["metformin", "glucophage"],
        "exclude_kw": [],
    },
    "on_other_oral_antidiabetic_prior": {
        "include_kw": ["glipizide", "glyburide", "glimepiride", "sitagliptin",
                        "januvia", "empagliflozin", "jardiance", "dapagliflozin",
                        "canagliflozin", "pioglitazone", "liraglutide", "semaglutide"],
        "exclude_kw": [],
    },
}


def _load_all(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    interim = resolve_path(config["data"]["interim_dir"])
    processed = resolve_path(config["data"]["processed_dir"])

    required = {
        "patients": interim / "patients.csv",
        "prescriptions": interim / "prescriptions.csv",
        "chartevents": interim / "chartevents.csv",
        "patient_admission_spine": processed / "patient_admission_spine.csv",
        "icustays_linked": processed / "icustays_linked.csv",
        "diagnoses_labeled": processed / "diagnoses_labeled.csv",
        "labs_labeled": processed / "labs_labeled.csv",
        "procedures_labeled": processed / "procedures_labeled.csv",
        "cohort": processed / "t2dm_cohort_patients.csv",
    }
    data = {}
    for name, path in required.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Required input '{name}' not found at {path}. "
                f"Run the earlier pipeline stages first (data_preprocessing -> "
                f"merge_tables -> diabetes_filter -> feature_engineering)."
            )
        if name == "chartevents":
            data[name] = _read_filtered(path, ["subject_id", "itemid", "charttime", "valuenum"], VITAL_ITEMS.keys())
        elif name == "labs_labeled":
            data[name] = _read_filtered(path, ["subject_id", "itemid", "charttime", "valuenum"], LAB_ITEMS.keys())
        elif name == "prescriptions":
            data[name] = pd.read_csv(path, usecols=["subject_id", "drug", "starttime"], low_memory=False)
        elif name == "diagnoses_labeled":
            data[name] = pd.read_csv(path, usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
                                     dtype={"icd_code": str}, low_memory=False)
        else:
            data[name] = pd.read_csv(path, low_memory=False)
        logger.info("Loaded '%s': %d rows.", name, len(data[name]))
    return data


CHUNK_ROWS = 2_000_000


def _read_filtered(path: Path, usecols: list[str], keep_itemids) -> pd.DataFrame:
    """Memory-safe loader for the very large event tables (chartevents,
    labevents): reads in chunks, keeps only the needed columns and only the
    itemids actually used as features. Same rows as a full read + filter."""
    keep = set(int(i) for i in keep_itemids)
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNK_ROWS, low_memory=False):
        parts.append(chunk[chunk["itemid"].isin(keep)])
    return pd.concat(parts, ignore_index=True)


# -----------------------------------------------------------------------------
# Vectorized "how many observations of this patient happened before time t"
# helper. Replaces the per-admission iterrows() loops, which were fine for 35
# patients but are O(n_admissions x n_rows) and infeasible on full MIMIC-IV.
# Results are identical (verified against the original on the demo data).
# -----------------------------------------------------------------------------
_KEY_MULT = np.int64(10**10)  # seconds-since-epoch fit below 1e10 (dates up to ~2286)


def _composite_key(subject_ids, times) -> np.ndarray:
    sec = pd.to_datetime(pd.Series(times)).values.astype("datetime64[s]").astype(np.int64)
    if len(sec) and (sec.min() < 0 or sec.max() >= _KEY_MULT):
        raise ValueError("Timestamp outside supported range for composite key.")
    return np.asarray(subject_ids, dtype=np.int64) * _KEY_MULT + sec


def _count_before(obs_subject, obs_time, q_subject, q_time) -> np.ndarray:
    """For each query (subject, t): number of obs rows with the same subject
    and obs_time strictly < t. NaT obs rows are ignored."""
    obs_time = pd.to_datetime(pd.Series(obs_time)).reset_index(drop=True)
    valid = obs_time.notna().values
    obs_keys = np.sort(_composite_key(np.asarray(obs_subject)[valid], obs_time[valid]))
    q_keys = _composite_key(q_subject, q_time)
    return np.searchsorted(obs_keys, q_keys, side="left") - np.searchsorted(
        obs_keys, np.asarray(q_subject, dtype=np.int64) * _KEY_MULT, side="left")


def build_index_admissions(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per admission belonging to a T2DM cohort patient (definition_A_broad).
    This is the set of decision points features will be built for."""
    cohort = data["cohort"]
    spine = data["patient_admission_spine"].copy()
    spine["admittime"] = pd.to_datetime(spine["admittime"])
    spine["dischtime"] = pd.to_datetime(spine["dischtime"])

    cohort_subject_ids = set(cohort.loc[cohort[COHORT_DEFINITION], "subject_id"])
    idx = spine[spine["subject_id"].isin(cohort_subject_ids)].copy()
    idx = idx.merge(
        cohort[["subject_id", "definition_A_broad", "definition_B_strict", "definition_C_robust"]],
        on="subject_id", how="left",
    )
    idx = idx.sort_values(["subject_id", "admittime"]).reset_index(drop=True)
    idx["decision_id"] = idx["hadm_id"]
    logger.info("Built %d index admissions (decision points) across %d cohort patients.",
                len(idx), idx["subject_id"].nunique())
    return idx


def add_demographic_features(idx: pd.DataFrame) -> pd.DataFrame:
    # anchor_age is the patient's age as of anchor_year. MIMIC shifts all of a
    # given patient's dates by the same random offset, so
    # (admission_year - anchor_year) is a valid within-patient elapsed time
    # even though the absolute calendar years are de-identified.
    idx["age_at_admission"] = idx["anchor_age"] + (idx["admittime"].dt.year - idx["anchor_year"])
    return idx


def add_admission_context_features(idx: pd.DataFrame) -> pd.DataFrame:
    idx["adm_is_ed_admission"] = idx["edregtime"].notna().astype(int) if "edregtime" in idx.columns else 0
    return idx


def add_prior_utilization_features(idx: pd.DataFrame, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    spine = data["patient_admission_spine"][["subject_id", "hadm_id", "admittime", "dischtime"]].copy()
    spine["admittime"] = pd.to_datetime(spine["admittime"])
    spine["dischtime"] = pd.to_datetime(spine["dischtime"])

    icu = data["icustays_linked"][["subject_id", "hadm_id", "intime"]].copy()
    icu["intime"] = pd.to_datetime(icu["intime"])

    n_prior_admissions = _count_before(spine["subject_id"], spine["admittime"], idx["subject_id"], idx["admittime"])

    # max dischtime over all PRIOR admissions (admittime < this admittime)
    sp = spine.sort_values(["subject_id", "admittime"]).reset_index(drop=True)
    sp["cum_max_disch"] = sp.groupby("subject_id")["dischtime"].cummax()
    first_pos = sp.groupby("subject_id").cumcount()  # position within subject
    subj_start = pd.Series(sp.index.values - first_pos.values, index=sp["subject_id"]).groupby(level=0).first()
    days_since_last_admission = np.full(len(idx), np.nan)
    has_prior = n_prior_admissions > 0
    if has_prior.any():
        rows = subj_start.reindex(idx["subject_id"].values[has_prior]).values + n_prior_admissions[has_prior] - 1
        last_disch = sp["cum_max_disch"].values[rows.astype(int)]
        adm = idx["admittime"].values[has_prior]
        days_since_last_admission[has_prior] = (adm - last_disch) / np.timedelta64(1, "s") / 86400

    had_prior_icu_stay = (_count_before(icu["subject_id"], icu["intime"], idx["subject_id"], idx["admittime"]) > 0).astype(int)

    idx["util_n_prior_admissions"] = n_prior_admissions
    idx["util_days_since_last_admission"] = days_since_last_admission
    idx["util_days_since_last_admission_missing"] = idx["util_days_since_last_admission"].isna().astype(int)
    idx["util_had_prior_icu_stay"] = had_prior_icu_stay
    return idx


def add_diagnosis_history_features(idx: pd.DataFrame, data: dict[str, pd.DataFrame], config: dict[str, Any]) -> pd.DataFrame:
    """Reuses Stage 4's classification rules, applied only to diagnosis rows
    from admissions that discharged BEFORE the current admission's admittime
    -- i.e. this admission's own diagnoses never leak into its own features."""
    rules = _load_code_rules(config)
    diagnoses = data["diagnoses_labeled"].copy()
    # Classify each UNIQUE (code, version) once, then map -- same result as
    # row-wise apply, but feasible for millions of diagnosis rows.
    uniq = diagnoses[["icd_code", "icd_version"]].drop_duplicates()
    uniq["diabetes_category"] = [_classify_code(c, v, rules) for c, v in zip(uniq["icd_code"], uniq["icd_version"])]
    diagnoses = diagnoses.merge(uniq, on=["icd_code", "icd_version"], how="left")

    spine = data["patient_admission_spine"][["subject_id", "hadm_id", "admittime", "dischtime"]].copy()
    spine["admittime"] = pd.to_datetime(spine["admittime"])
    spine["dischtime"] = pd.to_datetime(spine["dischtime"])
    diagnoses = diagnoses.merge(spine[["hadm_id", "dischtime"]], on="hadm_id", how="left")

    # Known-present complication codes (verified against this dataset in Stage 4's audit).
    complication_codes = {
        "E1121", "E1122", "E1136", "E1140", "E1142", "E1151", "E1152",
        "E11621", "E11622", "E11628", "E11649", "E1165", "E1169",
    }

    diagnoses = diagnoses[diagnoses["dischtime"].notna()]
    q_sid, q_t = idx["subject_id"], idx["admittime"]

    # distinct codes seen before admittime == codes whose FIRST dischtime < admittime
    first_code = diagnoses.groupby(["subject_id", "icd_code"], as_index=False)["dischtime"].min()
    n_prior_dx = _count_before(first_code["subject_id"], first_code["dischtime"], q_sid, q_t)

    def _any_prior(mask: pd.Series) -> np.ndarray:
        sub = diagnoses[mask]
        return (_count_before(sub["subject_id"], sub["dischtime"], q_sid, q_t) > 0).astype(int)

    has_prior_type2 = _any_prior(diagnoses["diabetes_category"] == "type2")
    has_prior_type1_conflict = _any_prior(diagnoses["diabetes_category"] == "type1")
    has_prior_secondary_dx = _any_prior(diagnoses["diabetes_category"] == "secondary")
    has_prior_complication = _any_prior(diagnoses["icd_code"].astype(str).isin(complication_codes))

    idx["dx_n_prior_distinct_diagnoses"] = n_prior_dx
    idx["dx_has_prior_type2_diagnosis"] = has_prior_type2
    idx["dx_has_prior_type1_conflict"] = has_prior_type1_conflict
    idx["dx_has_prior_secondary_diabetes"] = has_prior_secondary_dx
    idx["dx_has_prior_diabetic_complication"] = has_prior_complication
    return idx


def _last_value_and_recency(idx: pd.DataFrame, obs: pd.DataFrame, feature_name: str,
                             window_hours: float | None = None, window_days: float | None = None) -> pd.DataFrame:
    """For each row in idx (subject_id, admittime), find the most recent obs
    (subject_id, time, valuenum) strictly before admittime, the hours since
    that observation, a missingness flag, and a count of observations within
    the given lookback window. Uses merge_asof for the "last value" lookup
    (vectorized) and a per-subject searchsorted pass for the windowed count.
    """
    obs = obs.sort_values("time")
    idx_sorted = idx[["subject_id", "hadm_id", "admittime"]].sort_values("admittime")

    merged = pd.merge_asof(
        idx_sorted, obs[["subject_id", "time", "valuenum"]],
        left_on="admittime", right_on="time", by="subject_id", direction="backward",
    )
    merged = merged.rename(columns={"valuenum": f"{feature_name}_last", "time": f"{feature_name}_last_time"})

    hours_since = (merged["admittime"] - merged[f"{feature_name}_last_time"]).dt.total_seconds() / 3600
    merged[f"hours_since_{feature_name}"] = hours_since
    merged[f"{feature_name}_missing"] = merged[f"{feature_name}_last"].isna().astype(int)

    if window_hours is not None or window_days is not None:
        window = pd.Timedelta(hours=window_hours) if window_hours is not None else pd.Timedelta(days=window_days)
        counts = (_count_before(obs["subject_id"], obs["time"], merged["subject_id"], merged["admittime"])
                  - _count_before(obs["subject_id"], obs["time"], merged["subject_id"], merged["admittime"] - window))
        merged[f"n_{feature_name}_in_window"] = counts

    out_cols = [c for c in merged.columns if c not in ("admittime", f"{feature_name}_last_time", "subject_id")]
    return merged[["hadm_id"] + [c for c in out_cols if c != "hadm_id"]]


def add_lab_features(idx: pd.DataFrame, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    labs = data["labs_labeled"].copy()
    labs["time"] = pd.to_datetime(labs["charttime"])

    result = idx.copy()
    for itemid, feature_name in LAB_ITEMS.items():
        obs = labs[labs["itemid"] == itemid][["subject_id", "time", "valuenum"]]
        window_hours = None if feature_name in CHRONIC_LABS else ACUTE_LAB_WINDOW_HOURS
        window_days = CHRONIC_LAB_WINDOW_DAYS if feature_name in CHRONIC_LABS else None
        feat = _last_value_and_recency(idx, obs, f"lab_{feature_name}", window_hours=window_hours, window_days=window_days)
        result = result.merge(feat, on="hadm_id", how="left")
        n_available = int((feat[f"lab_{feature_name}_missing"] == 0).sum())
        logger.info("Lab feature 'lab_%s': %d/%d admissions have a prior value.", feature_name, n_available, len(idx))
    return result


def add_vital_features(idx: pd.DataFrame, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    chart = data["chartevents"][data["chartevents"]["itemid"].isin(VITAL_ITEMS.keys())].copy()
    chart["time"] = pd.to_datetime(chart["charttime"])

    result = idx.copy()
    for itemid, feature_name in VITAL_ITEMS.items():
        obs = chart[chart["itemid"] == itemid][["subject_id", "time", "valuenum"]]
        feat = _last_value_and_recency(idx, obs, f"vital_{feature_name}", window_hours=VITAL_WINDOW_HOURS)
        result = result.merge(feat, on="hadm_id", how="left")
        n_available = int((feat[f"vital_{feature_name}_missing"] == 0).sum())
        logger.info("Vital feature 'vital_%s': %d/%d admissions have a prior value.", feature_name, n_available, len(idx))
    return result


def add_medication_features(idx: pd.DataFrame, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rx = data["prescriptions"].copy()
    rx["starttime"] = pd.to_datetime(rx["starttime"])
    rx["drug_lower"] = rx["drug"].astype(str).str.lower()

    import re
    result = idx.copy()
    q_sid, q_t = idx["subject_id"], idx["admittime"]
    for feature_name, rule in MEDICATION_RULES.items():
        include_mask = rx["drug_lower"].str.contains("|".join(map(re.escape, rule["include_kw"])), regex=True)
        if rule["exclude_kw"]:
            include_mask &= ~rx["drug_lower"].str.contains("|".join(map(re.escape, rule["exclude_kw"])), regex=True)
        matched = rx[include_mask]
        values = (_count_before(matched["subject_id"], matched["starttime"], q_sid, q_t) > 0).astype(int)
        result[f"med_{feature_name}"] = values
        logger.info("Medication feature 'med_%s': %d/%d admissions positive.", feature_name, int(values.sum()), len(idx))

    rx_no_excl = rx[~rx["drug_lower"].str.contains("hyperkalemia", na=False) & rx["drug"].notna()]
    first_drug = rx_no_excl.groupby(["subject_id", "drug"], as_index=False)["starttime"].min()
    n_distinct = _count_before(first_drug["subject_id"], first_drug["starttime"], q_sid, q_t)
    result["med_n_prior_distinct_drugs"] = n_distinct
    return result


def add_procedure_features(idx: pd.DataFrame, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    proc = data["procedures_labeled"].copy()
    proc["chartdate"] = pd.to_datetime(proc["chartdate"])

    idx["proc_n_prior_procedures"] = _count_before(proc["subject_id"], proc["chartdate"], idx["subject_id"], idx["admittime"])
    return idx


FEATURE_METADATA: list[dict[str, str]] = [
    {"feature": "gender", "source_table": "patients", "source_column": "gender", "time_window": "static", "justification": "Standard demographic risk-adjustment covariate.", "type": "observed"},
    {"feature": "anchor_age", "source_table": "patients", "source_column": "anchor_age", "time_window": "static (as of anchor_year)", "justification": "Age is a well-established risk factor for T2DM complications and treatment tolerance.", "type": "observed"},
    {"feature": "admission_type", "source_table": "admissions", "source_column": "admission_type", "time_window": "at admission (known at decision time)", "justification": "Care-setting acuity context available at intake, not future information.", "type": "observed"},
    {"feature": "admission_location", "source_table": "admissions", "source_column": "admission_location", "time_window": "at admission", "justification": "Source-of-admission context (e.g. ED vs transfer) associated with acuity.", "type": "observed"},
    {"feature": "insurance", "source_table": "admissions", "source_column": "insurance", "time_window": "at admission", "justification": "Documented association with care access/treatment patterns in health-services literature.", "type": "observed"},
    {"feature": "adm_is_ed_admission", "source_table": "admissions", "source_column": "edregtime", "time_window": "at admission", "justification": "Whether the admission originated via the emergency department.", "type": "derived"},
    {"feature": "util_n_prior_admissions", "source_table": "patient_admission_spine (Phase 3)", "source_column": "admittime/dischtime", "time_window": "all history strictly before this admittime", "justification": "Prior utilization is a standard proxy for chronic-disease burden and instability.", "type": "derived"},
    {"feature": "util_days_since_last_admission", "source_table": "patient_admission_spine", "source_column": "dischtime", "time_window": "since most recent PRIOR discharge", "justification": "Recency of last hospital contact; short intervals suggest instability.", "type": "derived"},
    {"feature": "util_had_prior_icu_stay", "source_table": "icustays_linked", "source_column": "intime", "time_window": "any prior admission", "justification": "History of ICU-level acuity.", "type": "derived"},
    {"feature": "dx_n_prior_distinct_diagnoses", "source_table": "diagnoses_labeled (Phase 3)", "source_column": "icd_code", "time_window": "prior admissions only (dischtime < this admittime)", "justification": "Overall comorbidity burden proxy.", "type": "derived"},
    {"feature": "dx_has_prior_type2_diagnosis", "source_table": "diagnoses_labeled", "source_column": "icd_code, icd_version", "time_window": "prior admissions only", "justification": "Confirms T2DM was already diagnosed prior to this decision point (classified via Stage 4 rule set, not keyword match).", "type": "derived"},
    {"feature": "dx_has_prior_type1_conflict", "source_table": "diagnoses_labeled", "source_column": "icd_code, icd_version", "time_window": "prior admissions only", "justification": "Flags a possible Type 1/Type 2 coding conflict for downstream sensitivity handling.", "type": "derived"},
    {"feature": "dx_has_prior_diabetic_complication", "source_table": "diagnoses_labeled", "source_column": "icd_code", "time_window": "prior admissions only", "justification": "Presence of a coded diabetic complication (nephropathy/neuropathy/circulatory/skin) indicates disease severity relevant to treatment intensity.", "type": "derived"},
    {"feature": "lab_glucose_serum_last / hba1c_last / creatinine_last / ...", "source_table": "labs_labeled (Phase 3)", "source_column": "valuenum, charttime, itemid", "time_window": f"last value before admittime; acute labs windowed at {ACUTE_LAB_WINDOW_HOURS}h, HbA1c windowed at {CHRONIC_LAB_WINDOW_DAYS}d", "justification": "Glycemic control (glucose/HbA1c), renal function (creatinine/urea, relevant to medication safety), electrolytes (potassium/sodium, relevant to insulin therapy safety), hematology (hemoglobin/hematocrit affect HbA1c interpretation; WBC signals acute illness).", "type": "derived"},
    {"feature": "hours_since_lab_* / n_lab_*_in_window", "source_table": "labs_labeled", "source_column": "charttime", "time_window": "as above", "justification": "Explicit recency and observation-density features, required to represent irregular measurement timing rather than assuming regular sampling.", "type": "derived"},
    {"feature": "lab_*_missing", "source_table": "labs_labeled", "source_column": "(derived)", "time_window": "as above", "justification": "Explicit missingness indicator so absence of a prior lab is modeled, not silently imputed.", "type": "derived"},
    {"feature": "vital_heart_rate_last / nibp_systolic_last / ... ", "source_table": "chartevents (Phase 2)", "source_column": "valuenum, charttime, itemid", "time_window": f"last value before admittime, {VITAL_WINDOW_HOURS}h window for counts", "justification": "Baseline physiological status from any prior ICU stay; fingerstick glucose is a direct point-of-care glycemic marker.", "type": "derived"},
    {"feature": "med_on_insulin_prior", "source_table": "prescriptions (Phase 2)", "source_column": "drug, starttime", "time_window": "any prior prescription before this admittime", "justification": "Direct signal of treatment intensity/history; explicitly excludes insulin prescribed for hyperkalemia (not diabetes-related).", "type": "derived"},
    {"feature": "med_on_metformin_prior / med_on_other_oral_antidiabetic_prior", "source_table": "prescriptions", "source_column": "drug, starttime", "time_window": "any prior prescription", "justification": "First-line and second-line oral antidiabetic exposure history.", "type": "derived"},
    {"feature": "med_n_prior_distinct_drugs", "source_table": "prescriptions", "source_column": "drug, starttime", "time_window": "any prior prescription", "justification": "General medication-burden proxy (polypharmacy is associated with treatment complexity).", "type": "derived"},
    {"feature": "proc_n_prior_procedures", "source_table": "procedures_labeled (Phase 3)", "source_column": "chartdate", "time_window": "any prior admission", "justification": "General intervention/acuity history proxy.", "type": "derived"},
]


def save_feature_dictionary(config: dict[str, Any] | None = None) -> Path:
    if config is None:
        config = load_config()
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / "stage5_feature_dictionary.csv"
    pd.DataFrame(FEATURE_METADATA).to_csv(path, index=False)
    logger.info("Saved feature dictionary to %s", path)
    return path


def save_missingness_report(feature_table: pd.DataFrame, config: dict[str, Any] | None = None) -> Path:
    if config is None:
        config = load_config()
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    missing_pct = (feature_table.isna().mean() * 100).round(2).sort_values(ascending=False)
    df = missing_pct.reset_index()
    df.columns = ["feature", "missing_pct"]
    path = tables_dir / "stage5_feature_missingness.csv"
    df.to_csv(path, index=False)
    logger.info("Saved feature missingness report to %s", path)
    return path


def run_feature_engineering(config: dict[str, Any] | None = None) -> pd.DataFrame:
    if config is None:
        config = load_config()

    data = _load_all(config)
    global COHORT_DEFINITION
    COHORT_DEFINITION = config.get("cohort_definition", "definition_A_broad")
    logger.info("Cohort definition used for index admissions: %s", COHORT_DEFINITION)
    idx = build_index_admissions(data)
    idx = add_demographic_features(idx)
    idx = add_admission_context_features(idx)
    idx = add_prior_utilization_features(idx, data)
    idx = add_diagnosis_history_features(idx, data, config)
    idx = add_lab_features(idx, data)
    idx = add_vital_features(idx, data)
    idx = add_medication_features(idx, data)
    idx = add_procedure_features(idx, data)

    processed_dir = resolve_path(config["data"]["processed_dir"])
    out_path = processed_dir / "feature_table.csv"
    idx.to_csv(out_path, index=False)
    logger.info("Saved feature table (%d rows, %d columns) to %s", len(idx), idx.shape[1], out_path)

    save_feature_dictionary(config)
    save_missingness_report(idx, config)

    return idx


def main() -> None:
    cfg = load_config()
    run_feature_engineering(cfg)


if __name__ == "__main__":
    main()