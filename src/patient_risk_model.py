"""
Phase 8 (patient_risk_model.py) for SMART-OPRL.

Trains and evaluates supervised risk models for the 30-day readmission
target defined in pso_feature_selection.py, comparing standard baselines
(logistic regression, random forest, gradient boosting, XGBoost -- if
available) against a "proposed" model that uses the PSO-selected feature
subset from Phase 7 instead of the full feature set.

IMPORTANT INTERPRETIVE NOTE (do not remove): every metric in this module
describes PREDICTIVE ASSOCIATION between admission-level features and
30-day readmission. Nothing here should be read or reported as a CAUSAL
treatment effect -- e.g. "prior insulin exposure is associated with lower
predicted readmission risk" is NOT evidence that insulin causes lower
readmission risk. This distinction matters directly for how any of these
models' outputs may later inform the digital-twin reward function in
Phase 9 -- risk association, not causal effect, is what a supervised
model can license.

Design (reuses Phase 7's data pipeline for consistency, not reimplemented):
    - Train/val/test rows, imputation, and scaling all come from
      pso_feature_selection.load_modeling_data(), so this module is
      guaranteed to train/evaluate on the exact same rows PSO used.
    - class_weight='balanced' (or sample_weight equivalent) for every
      model, since positive-class prevalence is ~15-19% in this cohort.
    - Regularization strength (C=0.1 for logistic regression; shallow
      trees for RF/GB/XGB) is deliberately conservative given ~73
      training rows -- the same numerical-stability lesson learned while
      building Phase 7's PSO fitness function applies here too.
    - Bootstrap confidence intervals on test AUC (resampling), since the
      test set (n=16) is far too small for a single point estimate to be
      trustworthy on its own.
    - Stratified k-fold cross-validation on TRAIN ONLY as an additional,
      more stable estimate of model quality than the single train/val
      split alone.

Outputs:
    - outputs/models/<model_name>.joblib          (every trained model)
    - outputs/tables/stage8_model_comparison.csv   (all metrics, all models)
    - outputs/tables/stage8_predictions.csv        (per-row val+test predictions)
    - outputs/figures/stage8_calibration_curve.png
    - outputs/figures/stage8_confusion_matrices.png
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed
from src.pso_feature_selection import load_modeling_data

logger = get_logger(__name__)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("xgboost is not installed; the XGBoost model will be skipped, not fabricated.")

N_BOOTSTRAP = 1000
CV_FOLDS = 5


# =============================================================================
# Model definitions
# =============================================================================

def build_models() -> dict[str, Any]:
    """REVISION: hyperparameters were set for ~73 training rows (very shallow
    trees). With ~85k training admissions they are re-set to standard,
    moderately regularized values. Gradient Boosting now uses sklearn's
    histogram implementation (same algorithm family, far faster at this n)."""
    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=0,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
            l2_regularization=1.0, class_weight="balanced", random_state=0,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, tree_method="hist", eval_metric="logloss", n_jobs=-1,
            random_state=0, verbosity=0,
        )
    return models


def _fit(name: str, model: Any, X: np.ndarray, y: np.ndarray) -> Any:
    """Fit a model, routing class imbalance handling to whichever
    mechanism that model type actually supports."""
    if name == "XGBoost":
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model


# =============================================================================
# Evaluation
# =============================================================================

def _sensitivity_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return sensitivity, specificity


def _bootstrap_auc_ci(y_true: np.ndarray, y_proba: np.ndarray, groups: np.ndarray | None = None,
                      n_boot: int = N_BOOTSTRAP, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for AUC. REVISION: resamples PATIENTS
    (cluster bootstrap) when groups are given, because one patient
    contributes several admissions; a row-level bootstrap would give
    falsely narrow intervals."""
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y_true))
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_by_g = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_by_g[g] for g in rng.integers(0, len(uniq), size=len(uniq))])
        y_b, p_b = y_true[idx], y_proba[idx]
        if len(np.unique(y_b)) < 2:
            continue
        aucs.append(roc_auc_score(y_b, p_b))
    if len(aucs) < 10:
        return np.nan, np.nan
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def evaluate_model(model: Any, X: np.ndarray, y: np.ndarray, threshold: float = 0.5,
                   groups: np.ndarray | None = None) -> dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "brier_score": brier_score_loss(y, proba),
        # calibration-in-the-large: class-weighted training inflates predicted
        # probabilities, so report mean predicted vs observed rate explicitly
        "mean_predicted_risk": float(np.mean(proba)),
        "observed_rate": float(np.mean(y)),
        "n_rows": int(len(y)),
        "n_positive": int(np.sum(y)),
    }
    sens, spec = _sensitivity_specificity(y, pred)
    metrics["sensitivity"] = sens
    metrics["specificity"] = spec

    if len(np.unique(y)) >= 2:
        metrics["roc_auc"] = roc_auc_score(y, proba)
        metrics["pr_auc"] = average_precision_score(y, proba)
        ci_lo, ci_hi = _bootstrap_auc_ci(y, proba, groups)
        metrics["roc_auc_ci_lo"] = ci_lo
        metrics["roc_auc_ci_hi"] = ci_hi
    else:
        metrics["roc_auc"] = np.nan
        metrics["pr_auc"] = np.nan
        metrics["roc_auc_ci_lo"] = np.nan
        metrics["roc_auc_ci_hi"] = np.nan

    return metrics


def cross_validated_auc(name: str, model: Any, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """REVISION: patient-grouped, stratified k-fold CV on TRAIN only
    (StratifiedGroupKFold). Row-level folds let admissions of the same
    patient fall in both training and held-out folds (patient leakage)."""
    from sklearn.base import clone
    n_groups = len(np.unique(groups))
    k = min(CV_FOLDS, int(min(np.bincount(y))), n_groups)
    if k < 2:
        return np.nan, np.nan
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            m = _fit(name, clone(model), X[tr], y[tr])
            scores.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return (float(np.mean(scores)), float(np.std(scores))) if scores else (np.nan, np.nan)


# =============================================================================
# Main pipeline
# =============================================================================

def load_pso_selected_columns(data: dict[str, Any], config: dict[str, Any]) -> list[int]:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    path = tables_dir / "stage7_pso_selected_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"'{path}' not found. Run `python -m src.pso_feature_selection` first.")
    selected_df = pd.read_csv(path)
    selected_features = set(selected_df.loc[selected_df["selected"] == 1, "feature"])
    idx = [i for i, f in enumerate(data["feature_names"]) if f in selected_features]
    logger.info("Loaded %d PSO-selected feature indices.", len(idx))
    return idx


def run_patient_risk_model(config: dict[str, Any] | None = None) -> pd.DataFrame:
    if config is None:
        config = load_config()
    set_global_seed(config["random_seed"])

    data = load_modeling_data(config)
    pso_idx = load_pso_selected_columns(data, config)

    models_dir = resolve_path(config["output"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    results = []
    fitted_models = {}
    predictions_rows = []

    baseline_models = build_models()

    for name, model in baseline_models.items():
        logger.info("Training baseline model: %s (all %d features) -- this can take several minutes on full data", name, len(data["feature_names"]))
        _fit(name, model, data["X_train"], data["y_train"])
        fitted_models[name] = model

        cv_mean, cv_std = cross_validated_auc(name, model, data["X_train"], data["y_train"], np.asarray(data["subject_id_train"]))
        val_metrics = evaluate_model(model, data["X_val"], data["y_val"], groups=np.asarray(data["subject_id_val"]))
        test_metrics = evaluate_model(model, data["X_test"], data["y_test"], groups=np.asarray(data["subject_id_test"]))

        row = {"model": name, "feature_set": "all_features", "n_features": len(data["feature_names"]),
               "cv_auc_mean": cv_mean, "cv_auc_std": cv_std}
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        row.update({f"test_{k}": v for k, v in test_metrics.items()})
        results.append(row)

        joblib.dump(model, models_dir / f"{name.replace(' ', '_').lower()}_all_features.joblib")

        for split_name, X, y in [("val", data["X_val"], data["y_val"]), ("test", data["X_test"], data["y_test"])]:
            proba = model.predict_proba(X)[:, 1]
            for p, t in zip(proba, y):
                predictions_rows.append({"model": name, "feature_set": "all_features", "split": split_name,
                                          "y_true": int(t), "y_proba": float(p)})

    # ---- Proposed model: best baseline algorithm, refit on PSO-selected features ----
    best_baseline_name = max(results, key=lambda r: (r["val_roc_auc"] if not np.isnan(r["val_roc_auc"]) else -1))["model"]
    logger.info("Best baseline by validation AUC: %s -- building proposed model with its architecture + PSO features.", best_baseline_name)

    proposed_model = build_models()[best_baseline_name]
    X_train_pso = data["X_train"][:, pso_idx]
    X_val_pso = data["X_val"][:, pso_idx]
    X_test_pso = data["X_test"][:, pso_idx]

    _fit(best_baseline_name, proposed_model, X_train_pso, data["y_train"])
    fitted_models["Proposed (PSO-selected features)"] = proposed_model

    cv_mean, cv_std = cross_validated_auc(best_baseline_name, proposed_model, X_train_pso, data["y_train"], np.asarray(data["subject_id_train"]))
    val_metrics = evaluate_model(proposed_model, X_val_pso, data["y_val"], groups=np.asarray(data["subject_id_val"]))
    test_metrics = evaluate_model(proposed_model, X_test_pso, data["y_test"], groups=np.asarray(data["subject_id_test"]))

    row = {"model": f"Proposed ({best_baseline_name} + PSO features)", "feature_set": "pso_selected",
           "n_features": len(pso_idx), "cv_auc_mean": cv_mean, "cv_auc_std": cv_std}
    row.update({f"val_{k}": v for k, v in val_metrics.items()})
    row.update({f"test_{k}": v for k, v in test_metrics.items()})
    results.append(row)

    joblib.dump(proposed_model, models_dir / "proposed_pso_features.joblib")

    for split_name, X, y in [("val", X_val_pso, data["y_val"]), ("test", X_test_pso, data["y_test"])]:
        proba = proposed_model.predict_proba(X)[:, 1]
        for p, t in zip(proba, y):
            predictions_rows.append({"model": "Proposed (PSO-selected features)", "feature_set": "pso_selected",
                                      "split": split_name, "y_true": int(t), "y_proba": float(p)})

    # ---- Save everything ----
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_path = tables_dir / "stage8_model_comparison.csv"
    results_df.to_csv(results_path, index=False)
    logger.info("Saved model comparison table to %s", results_path)

    predictions_df = pd.DataFrame(predictions_rows)
    predictions_path = tables_dir / "stage8_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    logger.info("Saved per-row predictions to %s", predictions_path)

    save_calibration_plot(fitted_models, data, pso_idx, config)
    save_confusion_matrices(fitted_models, data, pso_idx, config)

    for _, r in results_df.iterrows():
        logger.info(
            "%s: val_auc=%.3f (95%%CI: predictive-association only, not causal) test_auc=%.3f [%.3f, %.3f]",
            r["model"], r["val_roc_auc"], r["test_roc_auc"], r["test_roc_auc_ci_lo"], r["test_roc_auc_ci_hi"],
        )

    return results_df


def save_calibration_plot(fitted_models: dict[str, Any], data: dict[str, Any], pso_idx: list[int], config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")

    for name, model in fitted_models.items():
        X_test = data["X_test"][:, pso_idx] if name.startswith("Proposed") else data["X_test"]
        y_test = data["y_test"]
        if len(np.unique(y_test)) < 2:
            continue
        proba = model.predict_proba(X_test)[:, 1]
        try:
            frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
            ax.plot(mean_pred, frac_pos, marker="o", label=name)
        except ValueError:
            continue

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(f"Calibration (test set, n={len(data['y_test'])} admissions)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = figures_dir / "stage8_calibration_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved calibration curve to %s", path)


def save_confusion_matrices(fitted_models: dict[str, Any], data: dict[str, Any], pso_idx: list[int], config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    n_models = len(fitted_models)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, fitted_models.items()):
        X_test = data["X_test"][:, pso_idx] if name.startswith("Proposed") else data["X_test"]
        y_test = data["y_test"]
        pred = (model.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["No readmit", "Readmit"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["No readmit", "Readmit"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(name, fontsize=9)

    fig.suptitle(f"Test-set confusion matrices (n={len(data['y_test'])} admissions, threshold 0.5)")
    fig.tight_layout()
    path = figures_dir / "stage8_confusion_matrices.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrices to %s", path)


def main() -> None:
    cfg = load_config()
    run_patient_risk_model(cfg)


if __name__ == "__main__":
    main()