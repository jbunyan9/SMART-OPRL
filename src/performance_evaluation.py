"""
Phase 12-13 (performance_evaluation.py) for SMART-OPRL.

The final pipeline stage: consolidates every comparison already produced by
earlier stages into one evaluation framework, runs feature-group and
RL-level ablation studies, and applies the statistical analysis (bootstrap
CIs, paired comparisons, effect sizes, multiple-comparison correction)
required by the project specification.

===============================================================================
SCOPE NOTE -- READ BEFORE INTERPRETING ABLATION RESULTS
===============================================================================
Full ablations at the RL level (retraining PPO from scratch for every
variant) are computationally expensive -- each run takes real wall-clock
minutes. Two RL-level ablations ARE genuinely retrained here (not
simulated/faked): "without safety penalties" and "without risk-improvement
reward". Both default to a REDUCED timestep budget (ABLATION_TIMESTEPS,
far below the main config's total_timesteps) purely for tractability. This
is stated explicitly in every output this module produces; increase
ABLATION_TIMESTEPS for publication-quality ablation numbers.

Feature-group ablations ("without patient history", "without comorbidity
features", "without medication features", "without PSO") are done at the
SUPERVISED RISK-MODEL level only (fast, sklearn-only retraining) rather
than by retraining the full RL pipeline for every state variant, which
would multiply the RL-retraining cost above by 4+. This is a deliberate,
disclosed scope decision, not a shortcut taken silently.
===============================================================================

Outputs:
    - outputs/tables/stage12_master_comparison.csv    (consolidated Stage 7/8/10 results)
    - outputs/tables/stage12_master_comparison.tex     (LaTeX version)
    - outputs/tables/stage12_feature_group_ablation.csv
    - outputs/tables/stage12_rl_ablation.csv
    - outputs/tables/stage12_statistical_tests.csv     (paired tests, effect sizes, corrected p-values)
    - outputs/figures/stage12_master_comparison.png
    - outputs/figures/stage12_ablation_summary.png
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed
from src.pso_feature_selection import load_modeling_data
from src.patient_risk_model import build_models, _fit
from src.ppo_training import train_ppo, run_policy_comparison, evaluate_policy, _ppo_policy, _random_policy, _no_change_policy
from src.digital_twin import rule_based_policy

logger = get_logger(__name__)

ABLATION_TIMESTEPS = 20_000  # see module docstring's scope note


# =============================================================================
# Part A: Consolidate existing Stage 7/8/10 results (no retraining)
# =============================================================================

def consolidate_existing_results(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    results = {}

    stage7 = tables_dir / "stage7_method_comparison.csv"
    if stage7.exists():
        df = pd.read_csv(stage7)
        df["evaluation_stage"] = "Stage 7: feature-selection method (predictive AUC)"
        results["feature_selection"] = df
        logger.info("Loaded Stage 7 feature-selection comparison (%d methods).", len(df))

    stage8 = tables_dir / "stage8_model_comparison.csv"
    if stage8.exists():
        df = pd.read_csv(stage8)
        df["evaluation_stage"] = "Stage 8: supervised risk model"
        results["risk_models"] = df
        logger.info("Loaded Stage 8 risk-model comparison (%d models).", len(df))

    stage10 = tables_dir / "stage10_policy_comparison.csv"
    if stage10.exists():
        df = pd.read_csv(stage10)
        df["evaluation_stage"] = "Stage 10: RL policy (simulation-based)"
        results["policies"] = df
        logger.info("Loaded Stage 10 policy comparison (%d policies).", len(df))

    return results


def save_master_comparison(results: dict[str, pd.DataFrame], config: dict[str, Any]) -> pd.DataFrame:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if "feature_selection" in results:
        for _, r in results["feature_selection"].iterrows():
            rows.append({"stage": r["evaluation_stage"], "method": r["method"], "n_features": r.get("n_selected"),
                         "primary_metric_name": "test_auc", "primary_metric_value": r.get("test_auc")})
    if "risk_models" in results:
        for _, r in results["risk_models"].iterrows():
            rows.append({"stage": r["evaluation_stage"], "method": r["model"], "n_features": r.get("n_features"),
                         "primary_metric_name": "test_roc_auc", "primary_metric_value": r.get("test_roc_auc")})
    if "policies" in results:
        for _, r in results["policies"].iterrows():
            rows.append({"stage": r["evaluation_stage"], "method": r["policy"], "n_features": np.nan,
                         "primary_metric_name": "mean_reward (simulation)", "primary_metric_value": r.get("mean_reward")})

    master = pd.DataFrame(rows)
    path = tables_dir / "stage12_master_comparison.csv"
    master.to_csv(path, index=False)
    logger.info("Saved master comparison table (%d rows) to %s", len(master), path)

    latex_path = tables_dir / "stage12_master_comparison.tex"
    with open(latex_path, "w") as f:
        f.write(master.to_latex(index=False, float_format="%.4f",
                                 caption="SMART-OPRL consolidated evaluation across pipeline stages. "
                                         "Stage 10 metrics are simulation-based policy evaluation, not clinical validation.",
                                 label="tab:master_comparison"))
    logger.info("Saved LaTeX version of master comparison table to %s", latex_path)

    return master


def save_master_comparison_plot(results: dict[str, pd.DataFrame], config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    n_panels = len(results)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.5))
    if n_panels == 1:
        axes = [axes]

    panel_specs = [
        ("feature_selection", "method", "test_auc", "Feature-selection methods\n(test AUC)"),
        ("risk_models", "model", "test_roc_auc", "Risk models\n(test AUC)"),
        ("policies", "policy", "mean_reward", "RL policies\n(mean reward, simulation-based)"),
    ]
    ax_i = 0
    for key, label_col, val_col, title in panel_specs:
        if key not in results:
            continue
        df = results[key]
        axes[ax_i].bar(df[label_col], df[val_col], color="steelblue")
        axes[ax_i].set_title(title, fontsize=10)
        axes[ax_i].tick_params(axis="x", rotation=35)
        ax_i += 1

    fig.suptitle("SMART-OPRL master comparison (Stage 10 panel: simulation-based, not clinical validation)")
    fig.tight_layout()
    path = figures_dir / "stage12_master_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved master comparison plot to %s", path)


# =============================================================================
# Part B: Feature-group ablation on the risk model (fast, sklearn-only)
# =============================================================================

def run_feature_group_ablation(config: dict[str, Any]) -> pd.DataFrame:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    sel = pd.read_csv(tables_dir / "stage7_pso_selected_features.csv")
    pso_df = sel[sel["selected"] == 1][["feature", "state_component"]]
    pso_features = pso_df["feature"].tolist()

    data = load_modeling_data(config)
    full_idx = {f: i for i, f in enumerate(data["feature_names"])}
    pso_feature_set = set(pso_features)
    # Ascending order by scanning data["feature_names"], matching EXACTLY how
    # patient_risk_model.py's load_pso_selected_columns() builds its index --
    # not the CSV's row order (sorted by component/name), which is a
    # DIFFERENT column order and silently changes tree-based models' results
    # under a fixed random_state (order affects which columns each internal
    # random feature-subsample draw picks).
    pso_idx_full = [i for i, f in enumerate(data["feature_names"]) if f in pso_feature_set]

    # Determine which algorithm to use: match the actual Proposed model.
    import joblib
    models_dir = resolve_path(config["output"]["models_dir"])
    proposed = joblib.load(models_dir / "proposed_pso_features.joblib")
    algo_name = type(proposed).__name__
    algo_map = {"RandomForestClassifier": "Random Forest", "LogisticRegression": "Logistic Regression",
                "GradientBoostingClassifier": "Gradient Boosting"}
    model_label = algo_map.get(algo_name, algo_name)

    def fit_eval(feature_subset_idx: list[int]) -> dict[str, float]:
        if len(feature_subset_idx) == 0:
            return {"test_auc": np.nan, "n_features": 0}
        model = build_models()[model_label] if model_label in build_models() else build_models()["Logistic Regression"]
        model = copy.deepcopy(model)
        X_train = data["X_train"][:, feature_subset_idx]
        X_test = data["X_test"][:, feature_subset_idx]
        _fit(model_label, model, X_train, data["y_train"])
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(data["y_test"], proba) if len(np.unique(data["y_test"])) >= 2 else np.nan
        return {"test_auc": auc, "n_features": len(feature_subset_idx)}

    ablations = {
        "Full PSO-selected state (baseline)": pso_idx_full,
        "Without patient history (h_t)": [i for i in pso_idx_full if pso_df.set_index("feature").loc[data["feature_names"][i], "state_component"] != "h_t"],
        "Without comorbidity/context (c_t)": [i for i in pso_idx_full if pso_df.set_index("feature").loc[data["feature_names"][i], "state_component"] != "c_t"],
        "Without medication history (m_t)": [i for i in pso_idx_full if pso_df.set_index("feature").loc[data["feature_names"][i], "state_component"] != "m_t"],
        "Without current observations (x_t)": [i for i in pso_idx_full if pso_df.set_index("feature").loc[data["feature_names"][i], "state_component"] != "x_t"],
    }

    rows = []
    for name, idx in ablations.items():
        # idx preserves the SAME column order as the original Stage 8
        # "Proposed" model (data["feature_names"] order), not an
        # independently-sorted order -- important because tree-based models
        # with a fixed random_state are sensitive to column order (it
        # affects which columns each internal random feature-subsample draw
        # picks), so a different order silently produces a different, only
        # superficially-comparable result. This ensures the baseline row
        # here reproduces Stage 8's original number exactly.
        result = fit_eval(idx)
        rows.append({"ablation": name, "model": model_label, **result})
        logger.info("Feature-group ablation '%s': n_features=%d, test_auc=%.4f", name, result["n_features"], result["test_auc"])

    # "Without PSO" = the Stage 8 all-features model, already trained -- report from disk, don't retrain.
    all_features_path = models_dir / f"{algo_name.lower().replace('classifier', '')}_all_features.joblib"
    matching = list(models_dir.glob("*_all_features.joblib"))
    stage8_df = pd.read_csv(tables_dir / "stage8_model_comparison.csv")
    matching_row = stage8_df[stage8_df["model"] == model_label]
    if len(matching_row) > 0:
        rows.append({
            "ablation": "Without PSO (all 114 features, Stage 8 result)", "model": model_label,
            "n_features": int(matching_row.iloc[0]["n_features"]) if "n_features" in matching_row else 114,
            "test_auc": matching_row.iloc[0]["test_roc_auc"],
        })
        logger.info("Feature-group ablation 'Without PSO': test_auc=%.4f (from Stage 8, not retrained here)", matching_row.iloc[0]["test_roc_auc"])

    df = pd.DataFrame(rows)
    path = tables_dir / "stage12_feature_group_ablation.csv"
    df.to_csv(path, index=False)
    logger.info("Saved feature-group ablation table to %s", path)
    return df


# =============================================================================
# Part C: RL-level ablations (genuinely retrained, reduced timestep budget)
# =============================================================================

def run_rl_ablations(config: dict[str, Any], ablation_timesteps: int = ABLATION_TIMESTEPS) -> pd.DataFrame:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    rows = []

    logger.info("=== RL ablation 1/2: WITHOUT safety penalties (%d timesteps) ===", ablation_timesteps)
    cfg_no_safety = copy.deepcopy(config)
    cfg_no_safety["ppo"]["total_timesteps"] = ablation_timesteps
    cfg_no_safety["safety"]["safety_violation_penalty"] = 0.0
    model_no_safety, _ = train_ppo(cfg_no_safety, model_filename="ppo_ablation_no_safety.zip", monitor_filename="stage12_ablation_no_safety_episodes")
    result_no_safety = evaluate_policy(_ppo_policy(model_no_safety), cfg_no_safety, split="val", n_episodes=10, seeds=[0, 1, 2])
    rows.append({
        "ablation": "Without safety penalties", "timesteps": ablation_timesteps,
        "mean_reward": result_no_safety["mean_reward"], "safety_violation_rate": result_no_safety["safety_violation_rate"],
        "mean_risk_reduction": result_no_safety["mean_risk_reduction"],
    })
    logger.info("Without safety penalties: safety_violation_rate=%.4f (compare to full PPO's Stage 10 result)", result_no_safety["safety_violation_rate"])

    logger.info("=== RL ablation 2/2: WITHOUT risk-improvement reward term (%d timesteps) ===", ablation_timesteps)
    cfg_no_risk = copy.deepcopy(config)
    cfg_no_risk["ppo"]["total_timesteps"] = ablation_timesteps
    cfg_no_risk.setdefault("reward_weights", {})["risk_improvement"] = 0.0
    model_no_risk, _ = train_ppo(cfg_no_risk, model_filename="ppo_ablation_no_risk_term.zip", monitor_filename="stage12_ablation_no_risk_term_episodes")
    result_no_risk = evaluate_policy(_ppo_policy(model_no_risk), cfg_no_risk, split="val", n_episodes=10, seeds=[0, 1, 2])
    rows.append({
        "ablation": "Without risk-improvement reward", "timesteps": ablation_timesteps,
        "mean_reward": result_no_risk["mean_reward"], "safety_violation_rate": result_no_risk["safety_violation_rate"],
        "mean_risk_reduction": result_no_risk["mean_risk_reduction"],
    })
    logger.info("Without risk-improvement reward: mean_risk_reduction=%.4f (compare to full PPO's Stage 10 result)", result_no_risk["mean_risk_reduction"])

    # Baseline for comparison: re-evaluate the ALREADY-TRAINED full PPO model at the same reduced episode count for a fair side-by-side.
    from stable_baselines3 import PPO as PPOClass
    models_dir = resolve_path(config["output"]["models_dir"])
    full_model = PPOClass.load(str(models_dir / "ppo_diabetes_twin.zip"))
    result_full = evaluate_policy(_ppo_policy(full_model), config, split="val", n_episodes=10, seeds=[0, 1, 2])
    rows.append({
        "ablation": "Full PPO (baseline, already trained in Stage 10)", "timesteps": config["ppo"]["total_timesteps"],
        "mean_reward": result_full["mean_reward"], "safety_violation_rate": result_full["safety_violation_rate"],
        "mean_risk_reduction": result_full["mean_risk_reduction"],
    })

    df = pd.DataFrame(rows)
    path = tables_dir / "stage12_rl_ablation.csv"
    df.to_csv(path, index=False)
    logger.info("Saved RL ablation table to %s", path)
    return df


# =============================================================================
# Part D: Statistical analysis (bootstrap CIs already exist in Stage 8/10;
# this adds paired comparisons, effect sizes, and multiple-comparison correction)
# =============================================================================

def run_statistical_tests(config: dict[str, Any]) -> pd.DataFrame:
    """Paired comparison of PPO vs each baseline's per-seed mean reward
    (5 seeds, from Stage 10), with effect size and Bonferroni-corrected
    p-values across the 3 comparisons."""
    logger.info("Re-evaluating all 4 Stage 10 policies per-seed for paired statistical comparison...")
    from stable_baselines3 import PPO as PPOClass
    models_dir = resolve_path(config["output"]["models_dir"])
    model = PPOClass.load(str(models_dir / "ppo_diabetes_twin.zip"))

    seeds = [0, 1, 2, 3, 4]
    policies = {"PPO": _ppo_policy(model), "Random": _random_policy,
                "No treatment change": _no_change_policy, "Rule-based": rule_based_policy}

    per_seed_reward = {}
    for name, fn in policies.items():
        seed_means = []
        for seed in seeds:
            result = evaluate_policy(fn, config, split="val", n_episodes=10, seeds=[seed])
            seed_means.append(result["mean_reward"])
        per_seed_reward[name] = np.array(seed_means)

    rows = []
    comparisons = [("PPO", "Random"), ("PPO", "No treatment change"), ("PPO", "Rule-based")]
    raw_pvalues = []
    for a, b in comparisons:
        x, y = per_seed_reward[a], per_seed_reward[b]
        stat, p = stats.wilcoxon(x, y) if not np.allclose(x, y) else (np.nan, 1.0)
        pooled_std = np.sqrt((x.std(ddof=1) ** 2 + y.std(ddof=1) ** 2) / 2)
        cohens_d = (x.mean() - y.mean()) / pooled_std if pooled_std > 0 else np.nan
        raw_pvalues.append(p)
        rows.append({"comparison": f"{a} vs {b}", "mean_diff": x.mean() - y.mean(), "cohens_d": cohens_d,
                      "wilcoxon_stat": stat, "p_value_raw": p})

    # Bonferroni correction across the 3 comparisons.
    corrected = np.minimum(np.array(raw_pvalues) * len(raw_pvalues), 1.0)
    for row, p_corr in zip(rows, corrected):
        row["p_value_bonferroni"] = p_corr
        row["significant_at_0.05"] = p_corr < 0.05

    df = pd.DataFrame(rows)
    tables_dir = resolve_path(config["output"]["tables_dir"])
    path = tables_dir / "stage12_statistical_tests.csv"
    df.to_csv(path, index=False)
    logger.info("Saved statistical test results to %s", path)
    return df


def save_ablation_summary_plot(feature_ablation: pd.DataFrame, rl_ablation: pd.DataFrame, config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].barh(feature_ablation["ablation"], feature_ablation["test_auc"], color="steelblue")
    axes[0].set_xlabel("Test AUC")
    axes[0].set_title("Feature-group ablation\n(risk model, PSO-selected state)", fontsize=10)
    axes[0].invert_yaxis()

    x = np.arange(len(rl_ablation))
    width = 0.35
    axes[1].bar(x - width / 2, rl_ablation["safety_violation_rate"], width, label="Safety-violation rate", color="firebrick")
    axes[1].bar(x + width / 2, rl_ablation["mean_risk_reduction"], width, label="Mean risk reduction", color="seagreen")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(rl_ablation["ablation"], rotation=20, ha="right", fontsize=8)
    axes[1].set_title(f"RL-level ablation\n(SIMULATION-BASED, {rl_ablation['timesteps'].iloc[0]} timesteps for ablation runs)", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].axhline(0, color="black", linewidth=0.5)

    fig.suptitle("SMART-OPRL ablation studies -- see module docstring for scope/tractability notes")
    fig.tight_layout()
    path = figures_dir / "stage12_ablation_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ablation summary plot to %s", path)


# =============================================================================
# Main
# =============================================================================

def run_performance_evaluation(config: dict[str, Any] | None = None, run_rl_ablation: bool = True) -> None:
    if config is None:
        config = load_config()
    set_global_seed(config["random_seed"])

    logger.info("=== Part A: Consolidating Stage 7/8/10 results ===")
    results = consolidate_existing_results(config)
    save_master_comparison(results, config)
    save_master_comparison_plot(results, config)

    logger.info("=== Part B: Feature-group ablation (risk model, fast) ===")
    feature_ablation = run_feature_group_ablation(config)

    rl_ablation = None
    if run_rl_ablation:
        logger.info("=== Part C: RL-level ablations (genuinely retrained, reduced timesteps) ===")
        rl_ablation = run_rl_ablations(config)
    else:
        logger.info("Skipping RL-level ablations (run_rl_ablation=False).")

    if rl_ablation is not None:
        save_ablation_summary_plot(feature_ablation, rl_ablation, config)

    logger.info("=== Part D: Statistical analysis ===")
    run_statistical_tests(config)

    logger.info("=== SMART-OPRL evaluation complete. All Stage 10+ results are SIMULATION-BASED, not clinical validation. ===")


def main() -> None:
    cfg = load_config()
    run_performance_evaluation(cfg)


if __name__ == "__main__":
    main()