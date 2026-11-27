"""
Phase 6 (patient_state_generation.py) for SMART-OPRL.

Converts the admission-level feature table (Phase 5) into time-indexed
patient-state sequences s_t = [x_t, h_t, m_t, c_t]:

    x_t  current clinical observations  (labs + vitals at this decision point)
    h_t  recent patient history         (prior utilization: admissions, ICU)
    m_t  medication / treatment info    (prior medication exposure)
    c_t  comorbidities & context        (demographics, admission context,
                                          prior-diagnosis / comorbidity flags)

Design notes:
    - Forward-filling was already handled correctly at the feature-engineering
      stage (Phase 5), where each lab uses a lookback window sized to its
      clinical cadence (e.g. HbA1c looks back ~400 days since it's checked
      infrequently; acute labs look back 72h). This module therefore does
      NOT apply a second, generic forward-fill -- doing so would risk
      carrying acute values across clinically implausible gaps, exactly
      what the project's "forward filling only when clinically justified"
      rule warns against.
    - Missingness indicators already exist per-feature from Phase 5
      (<feature>_missing) and are carried into the state vector as-is.
    - An explicit per-timestep OBSERVATION MASK is added here to distinguish
      real decision points from padding once sequences are fixed-length.
    - Categorical features are one-hot encoded using categories fit ONLY on
      the training split's patients, then applied unchanged to
      validation/test -- required to avoid leaking validation/test
      category information into the encoding.
    - The train/validation/test split is done at the PATIENT level
      (subject_id), never by row, per the project's anti-leakage rules.

Outputs:
    - data/processed/state_arrays.npz           (X, mask, subject_ids, splits -- the state matrix)
    - data/processed/patient_trajectory_file.csv (long-format: 1 row per real decision point)
    - outputs/tables/stage6_state_feature_dictionary.csv (feature -> state component, dtype, encoding)
    - outputs/tables/stage6_state_generation_report.csv  (sequence-length stats, split sizes, etc.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed

logger = get_logger(__name__)

MAX_SEQ_LEN = 10  # sequences longer than this keep the MOST RECENT MAX_SEQ_LEN admissions

# Non-feature columns: identifiers, raw timestamps, and cohort-definition
# flags. These are metadata that travels alongside the state, not part of
# the numeric state vector itself.
ID_COLUMNS = [
    "subject_id", "hadm_id", "decision_id", "admittime", "dischtime", "deathtime",
    "edregtime", "edouttime", "anchor_year", "anchor_year_group", "dod", "anchor_age",
    "definition_A_broad", "definition_B_strict", "definition_C_robust",
    "discharge_location", "language", "hospital_expire_flag",
]

CATEGORICAL_COLUMNS = ["gender", "admission_type", "admission_location", "insurance", "marital_status", "race"]

# State-component assignment for every engineered feature (Phase 5 columns).
# c_t: comorbidities & context | h_t: recent history | m_t: medication | x_t: current observations
COMPONENT_PREFIXES = {
    "x_t": ("lab_", "hours_since_lab_", "n_lab_", "vital_", "hours_since_vital_", "n_vital_"),
    "h_t": ("util_",),
    "m_t": ("med_",),
    "c_t": ("dx_", "proc_", "adm_", "age_at_admission", "gender", "admission_type",
            "admission_location", "insurance", "marital_status", "race"),
}


def assign_component(feature_name: str) -> str:
    for component, prefixes in COMPONENT_PREFIXES.items():
        if any(feature_name == p or feature_name.startswith(p) for p in prefixes):
            return component
    return "unassigned"


def load_feature_table(config: dict[str, Any]) -> pd.DataFrame:
    processed_dir = resolve_path(config["data"]["processed_dir"])
    path = processed_dir / "feature_table.csv"
    if not path.exists():
        raise FileNotFoundError(f"'{path}' not found. Run `python -m src.feature_engineering` first.")
    df = pd.read_csv(path)
    df["admittime"] = pd.to_datetime(df["admittime"])
    return df.sort_values(["subject_id", "admittime"]).reset_index(drop=True)


def split_patients(subject_ids: list[int], config: dict[str, Any]) -> dict[int, str]:
    """Patient-level train/val/test split (never by row), using the fractions
    in config.yaml and a fixed seed for reproducibility."""
    set_global_seed(config["random_seed"])
    rng = np.random.default_rng(config["random_seed"])

    ids = np.array(sorted(subject_ids))
    rng.shuffle(ids)

    train_frac = config["split"]["train_fraction"]
    val_frac = config["split"]["val_fraction"]
    n = len(ids)
    n_train = max(1, round(n * train_frac))
    n_val = max(1, round(n * val_frac))
    n_val = min(n_val, n - n_train - 1) if n - n_train > 1 else 0

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]

    assignment = {}
    for sid in train_ids:
        assignment[int(sid)] = "train"
    for sid in val_ids:
        assignment[int(sid)] = "val"
    for sid in test_ids:
        assignment[int(sid)] = "test"

    logger.info("Patient-level split: %d train, %d val, %d test (of %d total patients).",
                len(train_ids), len(val_ids), len(test_ids), n)
    return assignment


def fit_categorical_categories(df: pd.DataFrame, split_map: dict[int, str]) -> dict[str, list[str]]:
    """Determine one-hot categories from TRAIN patients only, per the
    project's rule that encoders must be fit only on the training set."""
    train_subject_ids = {sid for sid, split in split_map.items() if split == "train"}
    train_rows = df[df["subject_id"].isin(train_subject_ids)]

    categories = {}
    for col in CATEGORICAL_COLUMNS:
        cats = sorted(train_rows[col].dropna().unique().tolist())
        categories[col] = cats
        logger.info("Fit %d categories for '%s' from training patients: %s", len(cats), col, cats)
    return categories


def one_hot_encode(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Apply fixed (train-fit) one-hot categories to any split. Values not
    seen in training (including entirely new categories in val/test) map to
    an all-zero encoding rather than raising or fabricating a new column --
    this is the correct, leakage-safe behavior for unseen categories."""
    encoded = pd.DataFrame(index=df.index)
    for col, cats in categories.items():
        for cat in cats:
            encoded[f"{col}__{cat}"] = (df[col] == cat).astype(int)
    return encoded


def build_numeric_feature_frame(df: pd.DataFrame, categories: dict[str, list[str]]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Combine already-numeric Phase-5 features with one-hot-encoded
    categoricals into a single numeric feature frame, and return the
    feature -> state-component mapping used for the dictionary report."""
    numeric_cols = [c for c in df.columns if c not in ID_COLUMNS + CATEGORICAL_COLUMNS]
    numeric_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    encoded = one_hot_encode(df, categories)

    combined = pd.concat([numeric_df, encoded], axis=1)

    component_map = {}
    for col in numeric_cols:
        component_map[col] = assign_component(col)
    for col, cats in categories.items():
        for cat in cats:
            component_map[f"{col}__{cat}"] = assign_component(col)

    return combined, component_map


def build_sequences(
    df: pd.DataFrame, feature_frame: pd.DataFrame, split_map: dict[int, str], max_seq_len: int = MAX_SEQ_LEN
) -> tuple[np.ndarray, np.ndarray, list[int], list[str], pd.DataFrame]:
    """Build the fixed-length, padded state array.

    Returns:
        X       : float array (n_patients, max_seq_len, n_features), zero-padded
        mask    : bool array (n_patients, max_seq_len) -- True where a real
                  (non-padded) decision point exists
        subject_ids : list of subject_id per row of X, in order
        splits      : list of split label ('train'/'val'/'test') per subject_id
        trajectory  : long-format DataFrame, one row per REAL decision point,
                      with its sequence position -- the "patient trajectory file"
    """
    n_features = feature_frame.shape[1]
    subject_ids = sorted(df["subject_id"].unique())
    n_patients = len(subject_ids)

    X = np.zeros((n_patients, max_seq_len, n_features), dtype=np.float32)
    mask = np.zeros((n_patients, max_seq_len), dtype=bool)
    splits = []
    trajectory_rows = []

    # Vectorized (identical result to the original per-patient loop, which
    # scanned the whole table once per patient and is too slow for ~40k patients).
    df = df.reset_index(drop=True)
    sid_arr = df["subject_id"].values
    order = np.lexsort((np.arange(len(df)), sid_arr))           # stable: by subject, then original row order
    sorted_sid = sid_arr[order]
    rank_from_end = pd.Series(sorted_sid).groupby(sorted_sid).cumcount(ascending=False).values
    keep = order[rank_from_end < max_seq_len]                   # keep MOST RECENT admissions if truncating
    keep_sid = sid_arr[keep]
    t_pos = pd.Series(keep_sid).groupby(keep_sid).cumcount().values
    patient_idx = np.searchsorted(np.array(subject_ids), keep_sid)

    X[patient_idx, t_pos, :] = feature_frame.values[keep].astype(np.float32)
    mask[patient_idx, t_pos] = True
    trajectory_rows = pd.DataFrame({
        "subject_id": keep_sid,
        "seq_position": t_pos,
        "hadm_id": df["hadm_id"].values[keep],
        "admittime": df["admittime"].values[keep],
        "split": [split_map[int(s_)] for s_ in keep_sid],
    })
    splits = [split_map[int(sid)] for sid in subject_ids]

    trajectory = trajectory_rows.reset_index(drop=True)
    return X, mask, subject_ids, splits, trajectory


def save_state_arrays(X: np.ndarray, mask: np.ndarray, subject_ids: list[int], splits: list[str],
                       feature_names: list[str], config: dict[str, Any]) -> Path:
    processed_dir = resolve_path(config["data"]["processed_dir"])
    path = processed_dir / "state_arrays.npz"
    np.savez_compressed(
        path,
        X=X, mask=mask,
        subject_ids=np.array(subject_ids),
        splits=np.array(splits),
        feature_names=np.array(feature_names, dtype=object),
    )
    logger.info("Saved state arrays (X shape=%s, mask shape=%s) to %s", X.shape, mask.shape, path)
    return path


def save_state_feature_dictionary(component_map: dict[str, str], config: dict[str, Any]) -> Path:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"feature": f, "state_component": c} for f, c in component_map.items()]
    df = pd.DataFrame(rows).sort_values(["state_component", "feature"])
    path = tables_dir / "stage6_state_feature_dictionary.csv"
    df.to_csv(path, index=False)
    logger.info("Saved state feature dictionary (%d features) to %s", len(df), path)
    return path


def save_generation_report(X: np.ndarray, mask: np.ndarray, splits: list[str], config: dict[str, Any]) -> Path:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    seq_lengths = mask.sum(axis=1)
    split_counts = pd.Series(splits).value_counts().to_dict()

    rows = [
        {"metric": "n_patients", "value": X.shape[0]},
        {"metric": "max_seq_len", "value": X.shape[1]},
        {"metric": "n_features", "value": X.shape[2]},
        {"metric": "seq_len_min", "value": int(seq_lengths.min())},
        {"metric": "seq_len_median", "value": float(np.median(seq_lengths))},
        {"metric": "seq_len_max", "value": int(seq_lengths.max())},
        {"metric": "n_train_patients", "value": split_counts.get("train", 0)},
        {"metric": "n_val_patients", "value": split_counts.get("val", 0)},
        {"metric": "n_test_patients", "value": split_counts.get("test", 0)},
        {"metric": "pct_padded_timesteps", "value": round(100 * (1 - mask.sum() / mask.size), 2)},
    ]
    df = pd.DataFrame(rows)
    path = tables_dir / "stage6_state_generation_report.csv"
    df.to_csv(path, index=False)
    logger.info("Saved state generation report to %s", path)
    return path


def run_state_generation(config: dict[str, Any] | None = None) -> None:
    if config is None:
        config = load_config()

    df = load_feature_table(config)
    split_map = split_patients(df["subject_id"].unique().tolist(), config)

    categories = fit_categorical_categories(df, split_map)
    feature_frame, component_map = build_numeric_feature_frame(df, categories)
    feature_names = list(feature_frame.columns)

    X, mask, subject_ids, splits, trajectory = build_sequences(df, feature_frame, split_map)

    save_state_arrays(X, mask, subject_ids, splits, feature_names, config)

    processed_dir = resolve_path(config["data"]["processed_dir"])
    trajectory_path = processed_dir / "patient_trajectory_file.csv"
    trajectory.to_csv(trajectory_path, index=False)
    logger.info("Saved patient trajectory file (%d rows) to %s", len(trajectory), trajectory_path)

    save_state_feature_dictionary(component_map, config)
    save_generation_report(X, mask, splits, config)


def main() -> None:
    cfg = load_config()
    run_state_generation(cfg)


if __name__ == "__main__":
    main()
