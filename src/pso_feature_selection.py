"""
Phase 7 (pso_feature_selection.py) for SMART-OPRL.

Implements binary particle swarm optimization (BPSO) for feature selection
over the 114-feature admission-level state built in Phase 6, and compares
it against three baselines: all-features, L1 (Lasso-logistic), mutual
information, and recursive feature elimination (RFE).

Target label: this is the first stage that needs an actual prediction
target, which no earlier stage defined. We use 30-day unplanned
readmission (admit time of the patient's NEXT admission, if any, minus
this admission's OWN discharge time <= 30 days). This is a standard,
well-precedented healthcare ML outcome, computed entirely from information
that only becomes available AFTER this admission's decision point -- i.e.
it is a valid supervised-learning label, not a leaked feature. This label
definition is intentionally centralized here (compute_readmission_label)
so patient_risk_model.py (Phase 8) can import and reuse it unchanged.

Leakage-safety / project-rule compliance:
    - The train/val/test split is loaded from Phase 6's saved
      patient_trajectory_file.csv (not recomputed), so PSO uses the exact
      same patient-level assignment already fixed in Stage 6.
    - Categorical encoding categories, the missing-value imputer, and the
      feature scaler are all fit on TRAIN rows only, then applied unchanged
      to validation and test.
    - The TEST split is never touched during PSO's search or during the
      baseline selection methods' fitting -- it is evaluated exactly once,
      at the end, purely for the final comparison table.

Outputs:
    - outputs/tables/stage7_pso_selected_features.csv
    - outputs/tables/stage7_pso_convergence.csv
    - outputs/figures/stage7_pso_convergence.png
    - outputs/tables/stage7_method_comparison.csv
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed
from src.patient_state_generation import (
    CATEGORICAL_COLUMNS, build_numeric_feature_frame, one_hot_encode,
)

logger = get_logger(__name__)

# With ~73 training rows and up to 114 candidate features, this is an
# inherently extreme p>>n regime -- even with regularization, a handful of
# candidate feature subsets (especially the full 114-feature "all features"
# baseline) can transiently push logistic regression's internal
# optimization through numerically extreme intermediate values on some
# platforms/BLAS backends. This has been verified NOT to affect final
# results: every fitted model's predictions and metrics are checked to be
# finite before being used (see evaluate_fitness / evaluate_on_test).
# Suppressing the advisory RuntimeWarning here avoids flooding the console
# with thousands of non-actionable warning lines during PSO's ~3,000
# candidate evaluations; it does not change what is computed.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")


# =============================================================================
# Target label (shared with Phase 8 -- import this function, do not redefine)
# =============================================================================

# Readmission-label options (revision after peer review). Set any of these in
# configs/config.yaml under `label:` to override. All three default to True
# for the full-data analysis; set all to False to reproduce the original
# (demo) label exactly.
LABEL_DEFAULTS = {
    "exclude_in_hospital_death": True,      # index admission ended in death -> outcome undefined
    "exclude_death_within_30d": True,       # died <=30d after discharge with no readmission -> competing risk, excluded
    "unplanned_only": True,                 # only non-elective admissions count as readmissions
}
PLANNED_ADMISSION_TYPES = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION"}
READMIT_WINDOW_DAYS = 30


def compute_readmission_label(trajectory: pd.DataFrame, spine: pd.DataFrame,
                              options: dict[str, bool] | None = None) -> pd.Series:
    """30-day readmission label, indexed by hadm_id (vectorized).

    1 = next (unplanned) admission of the same patient starts within 30 days
        after this admission's discharge; 0 = no such admission.
    NaN = outcome undefined (missing dischtime, or excluded death -- see
    LABEL_DEFAULTS); such rows are dropped before modeling, never imputed.
    Note: a patient's final observed admission is labelled 0 (readmission to
    another hospital cannot be observed in MIMIC-IV) -- report as a limitation.
    """
    opts = {**LABEL_DEFAULTS, **(options or {})}
    sp = spine.copy()
    for c in ("admittime", "dischtime", "deathtime", "dod"):
        if c in sp.columns:
            sp[c] = pd.to_datetime(sp[c])

    idx = sp[sp["hadm_id"].isin(trajectory["hadm_id"].unique())][
        [c for c in ("subject_id", "hadm_id", "dischtime", "deathtime", "dod", "hospital_expire_flag") if c in sp.columns]
    ].copy()

    candidates = sp[["subject_id", "admittime", "admission_type"]].copy()
    if opts["unplanned_only"]:
        candidates = candidates[~candidates["admission_type"].astype(str).str.upper().isin(PLANNED_ADMISSION_TYPES)]

    has_disch = idx["dischtime"].notna()
    left = idx[has_disch].sort_values("dischtime")
    nxt = pd.merge_asof(
        left, candidates.dropna(subset=["admittime"]).sort_values("admittime").rename(columns={"admittime": "next_admit"}),
        left_on="dischtime", right_on="next_admit", by="subject_id",
        direction="forward", allow_exact_matches=False,
    )
    gap_days = (nxt["next_admit"] - nxt["dischtime"]).dt.total_seconds() / 86400
    label = (gap_days <= READMIT_WINDOW_DAYS).astype(float)
    label = pd.Series(label.values, index=nxt["hadm_id"].values)

    n_excl_inhosp = n_excl_post = 0
    if opts["exclude_in_hospital_death"]:
        died_in = nxt["deathtime"].notna() if "deathtime" in nxt else False
        if "hospital_expire_flag" in nxt:
            died_in = died_in | (nxt["hospital_expire_flag"] == 1)
        n_excl_inhosp = int(np.sum(died_in))
        label[np.asarray(died_in)] = np.nan
    if opts["exclude_death_within_30d"] and "dod" in nxt:
        post = ((nxt["dod"] - nxt["dischtime"]).dt.total_seconds() / 86400).between(0, READMIT_WINDOW_DAYS, inclusive="both")
        post &= (label.values == 0)
        n_excl_post = int(post.sum())
        label[np.asarray(post)] = np.nan

    out = pd.Series(np.nan, index=idx["hadm_id"].values, name="readmit_30d")
    out.loc[label.index] = label.values
    logger.info("Readmission label (%s): %d positive, %d negative, %d undefined "
                "(in-hospital death excluded: %d; death <=30d post-discharge excluded: %d).",
                ", ".join(f"{k}={v}" for k, v in opts.items()),
                int((out == 1).sum()), int((out == 0).sum()), int(out.isna().sum()), n_excl_inhosp, n_excl_post)
    return out


# =============================================================================
# Data assembly: reuse Phase 6's exact split + encoding logic
# =============================================================================

def load_modeling_data(config: dict[str, Any]) -> dict[str, Any]:
    processed_dir = resolve_path(config["data"]["processed_dir"])

    feature_table = pd.read_csv(processed_dir / "feature_table.csv")
    feature_table["admittime"] = pd.to_datetime(feature_table["admittime"])
    trajectory = pd.read_csv(processed_dir / "patient_trajectory_file.csv")
    spine = pd.read_csv(processed_dir / "patient_admission_spine.csv")

    label = compute_readmission_label(trajectory, spine, config.get("label"))

    df = feature_table[feature_table["hadm_id"].isin(trajectory["hadm_id"])].copy()
    df = df.merge(trajectory[["hadm_id", "split"]].drop_duplicates(), on="hadm_id", how="left")
    df["readmit_30d"] = df["hadm_id"].map(label)
    n_before = len(df)
    df = df.dropna(subset=["readmit_30d"]).reset_index(drop=True)
    logger.info("Modeling rows: %d (dropped %d with unknown outcome).", len(df), n_before - len(df))

    train_subject_ids = set(df.loc[df["split"] == "train", "subject_id"])
    categories = {}
    train_rows = df[df["subject_id"].isin(train_subject_ids)]
    for col in CATEGORICAL_COLUMNS:
        categories[col] = sorted(train_rows[col].dropna().unique().tolist())

    feature_frame, component_map = build_numeric_feature_frame(
        df.drop(columns=["split", "readmit_30d"]), categories
    )
    feature_names = list(feature_frame.columns)

    X = feature_frame.values.astype(float)
    y = df["readmit_30d"].values.astype(int)
    split = df["split"].values

    train_mask, val_mask, test_mask = split == "train", split == "val", split == "test"

    logger.info("Split sizes -- train: %d (pos=%d), val: %d (pos=%d), test: %d (pos=%d)",
                train_mask.sum(), y[train_mask].sum(), val_mask.sum(), y[val_mask].sum(),
                test_mask.sum(), y[test_mask].sum())

    # Impute (median) and scale, fit on TRAIN ONLY -- required by project rules.
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X[train_mask])
    X_val_imp = imputer.transform(X[val_mask])
    X_test_imp = imputer.transform(X[test_mask])

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_imp)
    X_val_s = scaler.transform(X_val_imp)
    X_test_s = scaler.transform(X_test_imp)

    return {
        "feature_names": feature_names,
        "component_map": component_map,
        "X_train": X_train_s, "y_train": y[train_mask],
        "X_val": X_val_s, "y_val": y[val_mask],
        "X_test": X_test_s, "y_test": y[test_mask],
        # Raw (imputed, NOT scaled) values -- needed by digital_twin.py, which
        # must operate in real clinical units (e.g. glucose in mg/dL) for its
        # safety thresholds to mean anything. Additive; does not change any
        # key already relied on by pso_feature_selection.py / patient_risk_model.py.
        "X_train_raw": X_train_imp, "X_val_raw": X_val_imp, "X_test_raw": X_test_imp,
        # Fitted (train-only) preprocessing objects, exposed so later stages
        # (digital_twin.py, ppo_training.py) can transform freshly-simulated
        # or raw states into the exact same space this data was prepared in,
        # rather than re-fitting a different imputer/scaler and silently
        # drifting from what the risk models were actually trained on.
        "imputer": imputer,
        "scaler": scaler,
        "categories": categories,
        # Row-level identifiers, aligned 1:1 with X_train/X_val/X_test rows,
        # so downstream code (digital_twin.py) can identify e.g. each
        # patient's first observed admission to build a genuinely empirical
        # initial-state distribution, rather than an arbitrary/fabricated one.
        "subject_id_train": df.loc[train_mask, "subject_id"].values,
        "subject_id_val": df.loc[val_mask, "subject_id"].values,
        "subject_id_test": df.loc[test_mask, "subject_id"].values,
        "admittime_train": df.loc[train_mask, "admittime"].values,
        "admittime_val": df.loc[val_mask, "admittime"].values,
        "admittime_test": df.loc[test_mask, "admittime"].values,
    }


# =============================================================================
# Binary PSO
# =============================================================================

def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(v, -30, 30)))


def _repair(mask: np.ndarray, min_features: int, max_features: int, rng: np.random.Generator) -> np.ndarray:
    n_selected = int(mask.sum())
    if n_selected < min_features:
        zero_idx = np.where(mask == 0)[0]
        n_needed = min(min_features - n_selected, len(zero_idx))
        flip = rng.choice(zero_idx, size=n_needed, replace=False)
        mask = mask.copy()
        mask[flip] = 1
    elif n_selected > max_features:
        one_idx = np.where(mask == 1)[0]
        n_remove = n_selected - max_features
        flip = rng.choice(one_idx, size=n_remove, replace=False)
        mask = mask.copy()
        mask[flip] = 0
    return mask


def _fit_lr(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.1)
    clf.fit(X, y)
    return clf


def build_fitness_folds(data: dict[str, Any], config: dict[str, Any], seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Patient-grouped inner CV folds built from the TRAINING split only.

    REVISION (reviewer comment 3): the original fitness was computed on the
    validation split, and the best of ~3,000 candidate subsets was then
    reported on that same split -- an optimistically biased estimate.
    Now PSO never sees validation or test data: fitness = mean AUC/Brier
    over GroupKFold folds of (a patient subsample of) the training split.
    """
    pso_cfg = config["pso"]
    k = int(pso_cfg.get("fitness_cv_folds", 3))
    n_sub = pso_cfg.get("fitness_subsample_patients", None)
    groups = np.asarray(data["subject_id_train"])
    rows = np.arange(len(groups))
    uniq = np.unique(groups)
    if n_sub is not None and len(uniq) > int(n_sub):
        rng = np.random.default_rng(seed)
        keep = rng.choice(uniq, size=int(n_sub), replace=False)
        rows = rows[np.isin(groups, keep)]
    folds = []
    for tr, te in GroupKFold(n_splits=k).split(rows, groups=groups[rows]):
        folds.append((rows[tr], rows[te]))
    logger.info("PSO fitness: %d-fold patient-grouped CV on %d training rows (%d patients); val/test untouched.",
                k, len(rows), len(np.unique(groups[rows])))
    return folds


def evaluate_fitness(mask: np.ndarray, data: dict[str, Any], folds: list[tuple[np.ndarray, np.ndarray]],
                     alpha: float, beta: float, gamma: float) -> tuple[float, float, float]:
    """Returns (J, cv_auc, cv_brier); J is MINIMIZED. Uses TRAINING data only.
    C=0.1 regularization kept from the original for numerical stability."""
    if mask.sum() == 0:
        return 1e6, 0.0, 1.0
    idx = np.where(mask == 1)[0]
    X, y = data["X_train"][:, idx], data["y_train"]
    aucs, briers = [], []
    for tr, te in folds:
        if len(np.unique(y[tr])) < 2:
            continue
        proba = _fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if not np.all(np.isfinite(proba)):
            return 1e6, 0.0, 1.0
        aucs.append(roc_auc_score(y[te], proba) if len(np.unique(y[te])) >= 2 else 0.5)
        briers.append(brier_score_loss(y[te], proba))
    if not aucs:
        return 1e6, 0.0, 1.0
    cv_auc, cv_brier = float(np.mean(aucs)), float(np.mean(briers))
    J = alpha * (1 - cv_auc) + beta * (mask.sum() / len(mask)) + gamma * cv_brier
    return J, cv_auc, cv_brier


def run_pso(data: dict[str, Any], config: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    pso_cfg = config["pso"]
    seed = config["random_seed"] if seed is None else seed
    n_particles = pso_cfg["n_particles"]
    n_iterations = pso_cfg["n_iterations"]
    patience = int(pso_cfg.get("early_stopping_patience", n_iterations))
    w = pso_cfg["inertia_weight"]
    c1 = pso_cfg["cognitive_coefficient"]
    c2 = pso_cfg["social_coefficient"]
    min_features = pso_cfg["min_features"]
    max_features = min(pso_cfg["max_features"], len(data["feature_names"]))
    alpha, beta, gamma = pso_cfg["fitness_alpha"], pso_cfg["fitness_beta"], pso_cfg["fitness_gamma"]

    n_features = len(data["feature_names"])
    rng = np.random.default_rng(seed)
    folds = build_fitness_folds(data, config, seed)
    cache: dict[bytes, tuple[float, float, float]] = {}

    def fitness(mask):
        key = mask.astype(np.uint8).tobytes()
        if key not in cache:
            cache[key] = evaluate_fitness(mask, data, folds, alpha, beta, gamma)
        return cache[key]

    positions = rng.integers(0, 2, size=(n_particles, n_features)).astype(float)
    for i in range(n_particles):
        positions[i] = _repair(positions[i], min_features, max_features, rng)
    velocities = rng.uniform(-1, 1, size=(n_particles, n_features))

    pbest_pos = positions.copy()
    pbest_fitness = np.full(n_particles, np.inf)
    gbest_pos, gbest_fitness, gbest_auc = None, np.inf, np.nan
    convergence, no_improve = [], 0

    for it in range(n_iterations):
        fitness_vals = np.zeros(n_particles)
        improved = False
        for i in range(n_particles):
            J, cv_auc, _ = fitness(positions[i])
            fitness_vals[i] = J
            if J < pbest_fitness[i]:
                pbest_fitness[i] = J
                pbest_pos[i] = positions[i].copy()
            if J < gbest_fitness - 1e-6:
                gbest_fitness, gbest_pos, gbest_auc = J, positions[i].copy(), cv_auc
                improved = True
        no_improve = 0 if improved else no_improve + 1
        convergence.append({"iteration": it, "best_fitness": gbest_fitness, "mean_fitness": float(fitness_vals.mean()),
                            "best_cv_auc": gbest_auc, "n_selected": int(gbest_pos.sum())})

        if (it + 1) % max(1, n_iterations // 10) == 0 or it == 0:
            logger.info("PSO seed %d iteration %d/%d: best_fitness=%.4f, train-CV AUC=%.4f, n_selected=%d",
                        seed, it + 1, n_iterations, gbest_fitness, gbest_auc, int(gbest_pos.sum()))
        if no_improve >= patience:
            logger.info("PSO seed %d: early stop at iteration %d (no improvement for %d iterations).", seed, it + 1, patience)
            break

        r1 = rng.uniform(0, 1, size=(n_particles, n_features))
        r2 = rng.uniform(0, 1, size=(n_particles, n_features))
        velocities = (w * velocities + c1 * r1 * (pbest_pos - positions) + c2 * r2 * (gbest_pos - positions))
        velocities = np.clip(velocities, -6, 6)
        probs = _sigmoid(velocities)
        new_positions = (rng.uniform(0, 1, size=(n_particles, n_features)) < probs).astype(float)
        for i in range(n_particles):
            new_positions[i] = _repair(new_positions[i], min_features, max_features, rng)
        positions = new_positions

    return {
        "seed": seed,
        "selected_mask": gbest_pos.astype(int),
        "best_fitness": gbest_fitness,
        "best_cv_auc": gbest_auc,
        "n_unique_subsets_evaluated": len(cache),
        "convergence": pd.DataFrame(convergence),
    }


# =============================================================================
# Baseline feature-selection methods (fit on TRAIN only, per project rules)
# =============================================================================

def baseline_all_features(data: dict[str, Any]) -> np.ndarray:
    return np.ones(len(data["feature_names"]), dtype=int)


def baseline_l1(data: dict[str, Any]) -> np.ndarray:
    cv_folds = 3 if min(np.bincount(data["y_train"])) >= 3 else 2
    clf = LogisticRegressionCV(
        penalty="l1", solver="liblinear", cv=cv_folds,
        # Constrained to C in [0.001, 10] rather than sklearn's default
        # (up to ~10,000, i.e. almost no regularization). With ~73 training
        # rows and up to 114 candidate features, weakly-regularized C values
        # let the model chase a quasi/perfectly-separable fit, driving
        # coefficients toward infinity (overflow warnings, unstable coefs).
        # Restricting the search range keeps every fold's fit numerically
        # stable while still letting CV pick the best strength within it.
        Cs=np.logspace(-3, 1, 10),
        class_weight="balanced", max_iter=1000, random_state=0,
        # NOT the default 'accuracy' scoring: with ~12% positive rate,
        # accuracy-based CV lets max regularization "win" trivially by
        # predicting the majority class. AUC scoring aligns this baseline
        # with the actual comparison metric used everywhere else.
        scoring="roc_auc",
    )
    clf.fit(data["X_train"], data["y_train"])
    mask = (np.abs(clf.coef_[0]) > 1e-6).astype(int)
    if mask.sum() == 0:
        # Still degenerate even with AUC scoring (can happen with very small
        # n) -- fall back to the single strongest-magnitude coefficient
        # across the regularization path rather than returning an unusable
        # empty selection.
        logger.warning("L1 baseline selected 0 features even with AUC scoring; falling back to strongest single coefficient.")
        idx = np.argmax(np.abs(clf.coef_[0]))
        mask[idx] = 1
    return mask


def baseline_mutual_info(data: dict[str, Any], k: int) -> np.ndarray:
    scores = mutual_info_classif(data["X_train"], data["y_train"], random_state=0)
    top_k_idx = np.argsort(scores)[::-1][:k]
    mask = np.zeros(len(scores), dtype=int)
    mask[top_k_idx] = 1
    return mask


def baseline_rfe(data: dict[str, Any], k: int) -> np.ndarray:
    estimator = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.1)
    selector = RFE(estimator, n_features_to_select=k, step=5)
    selector.fit(data["X_train"], data["y_train"])
    return selector.support_.astype(int)


# =============================================================================
# Reporting
# =============================================================================

N_BOOT = 1000


def _cluster_bootstrap_auc(y: np.ndarray, p: np.ndarray, groups: np.ndarray, seed: int = 0,
                           p_ref: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """Patient-level (cluster) bootstrap: resamples PATIENTS, not rows, since
    one patient contributes several admissions. Returns (ci_lo, ci_hi) for
    AUC and, if p_ref is given, (diff_ci_lo, diff_ci_hi) for AUC(p) - AUC(p_ref)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_by_g = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    aucs, diffs = [], []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        r = np.concatenate([rows_by_g[g] for g in pick])
        if len(np.unique(y[r])) < 2:
            continue
        a = roc_auc_score(y[r], p[r])
        aucs.append(a)
        if p_ref is not None:
            diffs.append(a - roc_auc_score(y[r], p_ref[r]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    dlo, dhi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan))
    return float(lo), float(hi), float(dlo), float(dhi)


def fit_and_predict(mask: np.ndarray, data: dict[str, Any], split: str) -> np.ndarray | None:
    idx = np.where(mask == 1)[0]
    if len(idx) == 0:
        return None
    clf = _fit_lr(data["X_train"][:, idx], data["y_train"])
    proba = clf.predict_proba(data[f"X_{split}"][:, idx])[:, 1]
    return proba if np.all(np.isfinite(proba)) else None


def evaluate_on_test(mask: np.ndarray, data: dict[str, Any]) -> dict[str, float]:
    proba = fit_and_predict(mask, data, "test")
    if proba is None or len(np.unique(data["y_test"])) < 2:
        return {"test_auc": np.nan, "test_brier": np.nan}
    return {"test_auc": roc_auc_score(data["y_test"], proba), "test_brier": brier_score_loss(data["y_test"], proba)}


def random_subset_baseline(data: dict[str, Any], k: int, n_draws: int = 20, seed: int = 0) -> dict[str, float]:
    """Same-size RANDOM feature subsets: does PSO beat chance selection?"""
    rng = np.random.default_rng(seed)
    n = len(data["feature_names"])
    vals, tests = [], []
    for _ in range(n_draws):
        m = np.zeros(n, dtype=int)
        m[rng.choice(n, size=k, replace=False)] = 1
        pv, pt = fit_and_predict(m, data, "val"), fit_and_predict(m, data, "test")
        if pv is not None and pt is not None:
            vals.append(roc_auc_score(data["y_val"], pv)); tests.append(roc_auc_score(data["y_test"], pt))
    return {"val_auc": float(np.mean(vals)), "val_auc_sd": float(np.std(vals)),
            "test_auc": float(np.mean(tests)), "test_auc_sd": float(np.std(tests))}


def save_pso_outputs(pso_result: dict[str, Any], data: dict[str, Any], config: dict[str, Any]) -> None:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    figures_dir = resolve_path(config["output"]["figures_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    mask = pso_result["selected_mask"]
    selected_df = pd.DataFrame({
        "feature": data["feature_names"],
        "selected": mask,
        "state_component": [data["component_map"].get(f, "unassigned") for f in data["feature_names"]],
    }).sort_values(["selected", "state_component"], ascending=[False, True])
    selected_path = tables_dir / "stage7_pso_selected_features.csv"
    selected_df.to_csv(selected_path, index=False)
    logger.info("Saved PSO-selected feature list (%d/%d selected) to %s",
                int(mask.sum()), len(mask), selected_path)

    conv_path = tables_dir / "stage7_pso_convergence.csv"
    pso_result["convergence"].to_csv(conv_path, index=False)
    logger.info("Saved PSO convergence history to %s", conv_path)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(pso_result["convergence"]["iteration"], pso_result["convergence"]["best_fitness"], label="Best fitness (gbest)")
    ax.plot(pso_result["convergence"]["iteration"], pso_result["convergence"]["mean_fitness"], label="Mean fitness (swarm)", alpha=0.6)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Fitness J (lower is better)")
    ax.set_title("Binary PSO Feature Selection -- Convergence")
    ax.legend()
    fig.tight_layout()
    fig_path = figures_dir / "stage7_pso_convergence.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    logger.info("Saved PSO convergence plot to %s", fig_path)


def run_comparison(data: dict[str, Any], pso_result: dict[str, Any], config: dict[str, Any]) -> pd.DataFrame:
    """All methods: selection on TRAIN only, model fit on TRAIN, evaluated on
    VAL and TEST (never used for selection) with patient-level bootstrap CIs,
    plus the bootstrap CI of each method's AUC difference vs 'All features'."""
    n_pso_selected = int(pso_result["selected_mask"].sum())
    methods = {
        "PSO (proposed)": pso_result["selected_mask"],
        "All features": baseline_all_features(data),
        "L1 (Lasso-logistic)": baseline_l1(data),
        "Mutual information": baseline_mutual_info(data, k=n_pso_selected),
        "RFE": baseline_rfe(data, k=n_pso_selected),
    }
    ref = {sp: fit_and_predict(methods["All features"], data, sp) for sp in ("val", "test")}

    rows = []
    for name, mask in methods.items():
        row = {"method": name, "n_selected": int(mask.sum())}
        for sp in ("val", "test"):
            y, g = data[f"y_{sp}"], np.asarray(data[f"subject_id_{sp}"])
            p = fit_and_predict(mask, data, sp)
            if p is None or len(np.unique(y)) < 2:
                continue
            lo, hi, dlo, dhi = _cluster_bootstrap_auc(y, p, g, seed=0, p_ref=None if name == "All features" else ref[sp])
            row.update({f"{sp}_auc": round(roc_auc_score(y, p), 4), f"{sp}_auc_ci_lo": round(lo, 4), f"{sp}_auc_ci_hi": round(hi, 4),
                        f"{sp}_brier": round(brier_score_loss(y, p), 4),
                        f"{sp}_auc_diff_vs_all_ci_lo": round(dlo, 4), f"{sp}_auc_diff_vs_all_ci_hi": round(dhi, 4)})
        rows.append(row)
        logger.info("Method '%s': n=%d, val_auc=%s, test_auc=%s [%s, %s]", name, int(mask.sum()),
                    row.get("val_auc"), row.get("test_auc"), row.get("test_auc_ci_lo"), row.get("test_auc_ci_hi"))

    rnd = random_subset_baseline(data, k=n_pso_selected)
    rows.append({"method": f"Random subsets (k={n_pso_selected}, 20 draws, mean)", "n_selected": n_pso_selected,
                 "val_auc": round(rnd["val_auc"], 4), "test_auc": round(rnd["test_auc"], 4),
                 "test_auc_ci_lo": round(rnd["test_auc"] - 1.96 * rnd["test_auc_sd"], 4),
                 "test_auc_ci_hi": round(rnd["test_auc"] + 1.96 * rnd["test_auc_sd"], 4)})
    logger.info("Random same-size subsets: test_auc=%.4f (sd %.4f)", rnd["test_auc"], rnd["test_auc_sd"])

    comparison_df = pd.DataFrame(rows)
    path = resolve_path(config["output"]["tables_dir"]) / "stage7_method_comparison.csv"
    comparison_df.to_csv(path, index=False)
    logger.info("Saved method comparison table to %s", path)
    return comparison_df


def save_stability(runs: list[dict[str, Any]], data: dict[str, Any], config: dict[str, Any]) -> None:
    """Selection stability across PSO seeds (reviewer comment 3/10)."""
    masks = np.array([r["selected_mask"] for r in runs])
    jac = [np.sum(masks[a] & masks[b]) / max(1, np.sum(masks[a] | masks[b]))
           for a in range(len(masks)) for b in range(a + 1, len(masks))]
    tables_dir = resolve_path(config["output"]["tables_dir"])
    pd.DataFrame([{"seed": r["seed"], "best_fitness": r["best_fitness"], "best_train_cv_auc": r["best_cv_auc"],
                   "n_selected": int(r["selected_mask"].sum()), "iterations_run": len(r["convergence"]),
                   "unique_subsets_evaluated": r["n_unique_subsets_evaluated"]} for r in runs]
                 ).to_csv(tables_dir / "stage7_pso_runs.csv", index=False)
    pd.DataFrame({"feature": data["feature_names"], "selection_frequency": masks.mean(axis=0)}
                 ).sort_values("selection_frequency", ascending=False).to_csv(
        tables_dir / "stage7_pso_selection_frequency.csv", index=False)
    logger.info("PSO stability over %d seeds: mean pairwise Jaccard = %s; features chosen in every run: %d",
                len(runs), f"{np.mean(jac):.3f}" if jac else "n/a", int((masks.mean(axis=0) == 1).sum()))


def run_pso_feature_selection(config: dict[str, Any] | None = None) -> None:
    if config is None:
        config = load_config()
    set_global_seed(config["random_seed"])

    data = load_modeling_data(config)
    logger.info("Loaded modeling data: %d features, train=%d/val=%d/test=%d rows.",
                len(data["feature_names"]), len(data["y_train"]), len(data["y_val"]), len(data["y_test"]))

    n_runs = int(config["pso"].get("n_runs", 1))
    runs = [run_pso(data, config, seed=config["random_seed"] + r) for r in range(n_runs)]
    best = min(runs, key=lambda r: r["best_fitness"])  # chosen on TRAIN-CV fitness only
    logger.info("Selected PSO run: seed %d (lowest train-CV fitness).", best["seed"])
    save_pso_outputs(best, data, config)
    save_stability(runs, data, config)
    run_comparison(data, best, config)


def main() -> None:
    cfg = load_config()
    run_pso_feature_selection(cfg)


if __name__ == "__main__":
    main()