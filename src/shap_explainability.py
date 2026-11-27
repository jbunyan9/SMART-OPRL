"""
Phase 11 (shap_explainability.py) for SMART-OPRL.

Explains, using SHAP, the four artifacts the project spec requires:
    1. The Stage 8 supervised risk model
    2. Whether Stage 7's PSO-selected features are actually the informative
       ones, cross-checked against an independent method (SHAP on the
       full 114-feature model)
    3. The digital twin's transition model, WHERE POSSIBLE (see note below)
    REVISION: (4) now explains the revised PPO policies globally, across seeds,
    with feature-group shares and an action-by-glucose clinical-alignment table.
    4. The Stage 10 PPO policy's action choices, via a feature-attribution
       method adapted to a stochastic-policy network

===============================================================================
SHAP IDENTIFIES MODEL-OUTPUT ASSOCIATIONS. IT DOES NOT ESTABLISH CAUSALITY.
===============================================================================
A high SHAP value for "prior insulin exposure" pushing predicted readmission
risk down means the trained model's OUTPUT depends on that feature in that
direction -- it is not evidence that insulin CAUSES lower readmission risk,
and it must never be reported as such. This applies equally to every plot
and table this module produces, including the PPO policy explanations.

NOTE on (3): the digital twin's transition dynamics (Phase 9) are a
documented RULE-BASED perturbation, not a fitted model -- there is nothing
for SHAP to attribute for the dynamics themselves. What IS explainable, and
covered here, is the digital twin's dependence on the Stage 8 risk model
inside its reward function -- which is exactly the risk-model SHAP analysis
in this module. This is stated explicitly rather than silently skipped.
===============================================================================

Outputs:
    - outputs/figures/stage11_shap_summary_risk_model.png
    - outputs/figures/stage11_shap_global_importance.png
    - outputs/figures/stage11_shap_dependence_<feature>.png  (top features)
    - outputs/figures/stage11_shap_individual_patient.png
    - outputs/figures/stage11_shap_policy_action_explanation.png
    - outputs/tables/stage11_shap_feature_importance.csv
    - outputs/tables/stage11_pso_vs_shap_validity.csv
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
import shap
from stable_baselines3 import PPO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed
from src.pso_feature_selection import load_modeling_data
from src.digital_twin import DiabetesDigitalTwinEnv, ACTION_NAMES, SIM_FEATURES, GLUCOSE_FEATURE, HBA1C_FEATURE

logger = get_logger(__name__)

warnings.filterwarnings("ignore", category=UserWarning, module="shap")

N_EXPLAIN_ROWS = 2000          # validation rows explained for the risk models
N_POLICY_QUERY_STATES = 300    # states explained per PPO seed
POLICY_SEEDS = [0, 1, 2]       # PPO training seeds explained (stability of attributions)
GLUCOSE_BINS = [0, 70, 100, 140, 180, 250, 10_000]
GLUCOSE_BIN_LABELS = ["<70", "70-99", "100-139", "140-180", "181-250", ">250"]


# =============================================================================
# 1) Risk-model SHAP explanation (Stage 8's "Proposed" PSO-feature model)
# =============================================================================

def _load_pso_selected_names(config: dict[str, Any]) -> list[str]:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    sel = pd.read_csv(tables_dir / "stage7_pso_selected_features.csv")
    return sel.loc[sel["selected"] == 1, "feature"].tolist()


def explain_risk_model(config: dict[str, Any]) -> shap.Explanation:
    models_dir = resolve_path(config["output"]["models_dir"])
    proposed_path = models_dir / "proposed_pso_features.joblib"
    if not proposed_path.exists():
        raise FileNotFoundError(f"'{proposed_path}' not found. Run `python -m src.patient_risk_model` first.")
    model = joblib.load(proposed_path)

    data = load_modeling_data(config)
    pso_features_unordered = _load_pso_selected_names(config)
    pso_set = set(pso_features_unordered)
    # Ascending order by scanning data["feature_names"] -- NOT the CSV's row
    # order. Must exactly match how patient_risk_model.py trained this model.
    # Verified directly: using CSV order instead of this order silently feeds
    # the model scrambled columns and produces materially different
    # predictions (confirmed via a live comparison, ~0.06-0.15 absolute
    # probability error per patient) -- SHAP explanations computed on the
    # wrong order would explain a different, incorrect model behavior.
    pso_features = [f for f in data["feature_names"] if f in pso_set]
    pso_idx = [data["feature_names"].index(f) for f in pso_features]

    X_train_pso = data["X_train"][:, pso_idx]
    X_val_pso = data["X_val"][:, pso_idx]
    rng = np.random.default_rng(config["random_seed"])
    if len(X_val_pso) > N_EXPLAIN_ROWS:   # REVISION: a fixed random sample of validation rows keeps runtime practical
        X_val_pso = X_val_pso[rng.choice(len(X_val_pso), N_EXPLAIN_ROWS, replace=False)]

    logger.info("Explaining risk model (%s) on %d PSO-selected features...", type(model).__name__, len(pso_features))

    # shap.Explainer auto-dispatches to a fast TreeExplainer for tree models
    # (RF/GB/XGBoost) or a general/permutation explainer otherwise (e.g.
    # LogisticRegression) -- kept generic so this works regardless of which
    # algorithm Stage 8 happened to pick as the best baseline.
    background = shap.sample(X_train_pso, min(30, len(X_train_pso)), random_state=config["random_seed"])
    try:
        explainer = shap.Explainer(model, background, feature_names=pso_features)
        explanation = explainer(X_val_pso)
    except Exception as exc:
        logger.warning("Fast explainer failed (%s); falling back to permutation explainer.", exc)
        explainer = shap.explainers.Permutation(model.predict_proba, background, feature_names=pso_features)
        explanation = explainer(X_val_pso)

    # For binary classifiers, some explainers return a 3D array
    # (samples, features, classes) -- take the positive class (index 1).
    if explanation.values.ndim == 3:
        explanation = explanation[:, :, 1]

    return explanation, model, data, pso_features, pso_idx


def save_risk_model_plots(explanation: shap.Explanation, config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Global feature-importance bar plot (top 20)
    plt.figure(figsize=(8, 7))
    shap.plots.bar(explanation, max_display=20, show=False)
    plt.title("Global feature importance -- risk model\n(mean |SHAP value|; association, not causal effect)")
    plt.tight_layout()
    plt.savefig(figures_dir / "stage11_shap_global_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # SHAP summary (beeswarm)
    plt.figure(figsize=(8, 7))
    shap.plots.beeswarm(explanation, max_display=20, show=False)
    plt.title("SHAP summary -- risk model (validation set)")
    plt.tight_layout()
    plt.savefig(figures_dir / "stage11_shap_summary_risk_model.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Dependence plots for the top 3 features by mean |SHAP|
    mean_abs = np.abs(explanation.values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:3]
    for i in top_idx:
        feat = explanation.feature_names[i]
        plt.figure(figsize=(6, 5))
        shap.plots.scatter(explanation[:, i], show=False)
        plt.title(f"SHAP dependence -- {feat}\n(association with predicted risk, not a causal dose-response curve)")
        plt.tight_layout()
        safe_name = feat.replace("/", "_")
        plt.savefig(figures_dir / f"stage11_shap_dependence_{safe_name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Individual-patient explanation (waterfall) for one validation row
    plt.figure(figsize=(10, 7))
    shap.plots.waterfall(explanation[0], max_display=15, show=False)
    plt.title("Individual patient explanation (validation row 0)\nWhy the model scored this patient this way -- association, not causal", fontsize=10)
    plt.tight_layout()
    plt.savefig(figures_dir / "stage11_shap_individual_patient.png", dpi=150, bbox_inches="tight")
    plt.close()

    logger.info("Saved 4 risk-model SHAP figure sets to %s", figures_dir)


def save_feature_importance_table(explanation: shap.Explanation, component_map: dict[str, str], config: dict[str, Any]) -> pd.DataFrame:
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    mean_abs = np.abs(explanation.values).mean(axis=0)
    df = pd.DataFrame({
        "feature": explanation.feature_names,
        "mean_abs_shap": mean_abs,
        "state_component": [component_map.get(f, "unassigned") for f in explanation.feature_names],
    }).sort_values("mean_abs_shap", ascending=False)
    path = tables_dir / "stage11_shap_feature_importance.csv"
    df.to_csv(path, index=False)
    logger.info("Saved SHAP feature importance table to %s", path)
    return df


# =============================================================================
# 2) Validity check: did PSO select the features SHAP independently finds
#    important, using the "all features" model trained in Stage 8?
# =============================================================================

def validate_pso_selection_against_shap(config: dict[str, Any], pso_features: list[str], proposed_model_class: str) -> pd.DataFrame:
    models_dir = resolve_path(config["output"]["models_dir"])

    # Prefer the SAME algorithm family as the actual "Proposed" model, so
    # this is an apples-to-apples comparison (same algorithm, full features
    # vs PSO features) rather than comparing against an arbitrary different
    # algorithm. Falls back to any available "*_all_features.joblib" if the
    # matching one isn't found, but logs which case occurred rather than
    # silently picking whatever a directory listing happens to return first
    # (file-listing order is not guaranteed consistent across OSes/filesystems).
    class_to_file_prefix = {
        "RandomForestClassifier": "random_forest",
        "LogisticRegression": "logistic_regression",
        "GradientBoostingClassifier": "gradient_boosting",
        "HistGradientBoostingClassifier": "gradient_boosting",
        "XGBClassifier": "xgboost",
    }
    preferred_prefix = class_to_file_prefix.get(proposed_model_class)
    preferred_path = models_dir / f"{preferred_prefix}_all_features.joblib" if preferred_prefix else None

    if preferred_path is not None and preferred_path.exists():
        model_path = preferred_path
        logger.info("Using the SAME algorithm family (%s) as the Proposed model for an apples-to-apples comparison.", proposed_model_class)
    else:
        candidates = sorted(models_dir.glob("*_all_features.joblib"))
        if not candidates:
            logger.warning("No '*_all_features.joblib' model found; skipping PSO-vs-SHAP validity check.")
            return pd.DataFrame()
        model_path = candidates[0]
        logger.warning(
            "No matching '%s_all_features.joblib' found for the Proposed model's algorithm (%s); "
            "falling back to %s. Comparison is across different algorithm families -- interpret accordingly.",
            preferred_prefix, proposed_model_class, model_path.name,
        )

    model = joblib.load(model_path)
    logger.info("Cross-checking PSO selection against SHAP on the full-feature model (%s)...", model_path.name)

    data = load_modeling_data(config)
    background = shap.sample(data["X_train"], min(30, len(data["X_train"])), random_state=config["random_seed"])
    X_val = data["X_val"]
    if len(X_val) > N_EXPLAIN_ROWS:
        X_val = X_val[np.random.default_rng(config["random_seed"]).choice(len(X_val), N_EXPLAIN_ROWS, replace=False)]
    try:
        explainer = shap.Explainer(model, background, feature_names=data["feature_names"])
        explanation = explainer(X_val)
    except Exception as exc:
        logger.warning("Fast explainer failed (%s); falling back to permutation explainer.", exc)
        explainer = shap.explainers.Permutation(model.predict_proba, background, feature_names=data["feature_names"])
        explanation = explainer(X_val)

    if explanation.values.ndim == 3:
        explanation = explanation[:, :, 1]

    mean_abs = np.abs(explanation.values).mean(axis=0)
    full_importance = pd.DataFrame({"feature": data["feature_names"], "shap_importance_full_model": mean_abs})
    full_importance["shap_rank_full_model"] = full_importance["shap_importance_full_model"].rank(ascending=False).astype(int)
    full_importance["pso_selected"] = full_importance["feature"].isin(pso_features)
    full_importance = full_importance.sort_values("shap_rank_full_model")

    n_selected = len(pso_features)
    top_k_pso_overlap = full_importance.head(n_selected)["pso_selected"].mean()
    logger.info(
        "Of the top %d SHAP-ranked features in the full-feature model, %.0f%% were also selected by PSO "
        "(agreement between independent selection methods, not proof either is 'correct').",
        n_selected, top_k_pso_overlap * 100,
    )

    tables_dir = resolve_path(config["output"]["tables_dir"])
    path = tables_dir / "stage11_pso_vs_shap_validity.csv"
    full_importance.to_csv(path, index=False)
    logger.info("Saved PSO-vs-SHAP validity table to %s", path)
    return full_importance


# =============================================================================
# 4) PPO policy explanation -- REVISED (reviewer comment 9)
# =============================================================================
# Revision: (a) explains the revised PPO policies (several training seeds, with
# the fixed input normalization they were trained with); (b) GLOBAL attribution
# over hundreds of states the policy actually visits on held-out test patients,
# not 5 hand-picked states; (c) feature-GROUP shares, to check directly whether
# decisions are driven by glycaemic state or by observation-process artifacts
# (missingness / recency / measurement counts), which dominated the original
# policy; (d) a clinical-alignment table: action choice by observed glucose band.

def _feature_group(name: str) -> str:
    if name in (GLUCOSE_FEATURE, HBA1C_FEATURE):
        return "Glycaemic state (glucose, HbA1c)"
    if name in SIM_FEATURES:
        return "Treatment history (level, recent changes, monitoring)"
    if name.endswith("_missing") or name.startswith("hours_since_") or (name.startswith("n_") and name.endswith("_in_window")):
        return "Observation process (missingness / recency / counts)"
    return "Other patient context (labs, history, demographics, admission)"


def _policy_action_probs_fn(model: PPO, mean: np.ndarray, sd: np.ndarray):
    """state (raw twin units) -> action probabilities, applying the SAME fixed
    normalization the policy was trained with."""
    import torch
    def fn(states: np.ndarray) -> np.ndarray:
        x = np.clip((np.asarray(states, dtype=np.float32) - mean) / sd, -10, 10)
        with torch.no_grad():
            obs_tensor, _ = model.policy.obs_to_tensor(x)
            return model.policy.get_distribution(obs_tensor).distribution.probs.cpu().numpy()
    return fn


def _collect_policy_states(model, config, policy_fn, n_episodes: int, seed_base: int):
    env = DiabetesDigitalTwinEnv(config, split="test", seed=seed_base)
    states, actions, glucose = [], [], []
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed_base + ep)
        done = False
        while not done:
            a = policy_fn(env, state)
            states.append(state.copy()); actions.append(a); glucose.append(float(state[env._g]))
            state, _, term, trunc, _ = env.step(a)
            done = term or trunc
    return np.array(states), np.array(actions), np.array(glucose), env.feature_names


def explain_ppo_policy(config: dict[str, Any], timesteps: int | None = None) -> pd.DataFrame:
    from src.rl_experiments import obs_stats, ppo_policy, train_or_load
    timesteps = timesteps or config["ppo"]["total_timesteps"]
    mean, sd = obs_stats(config)
    tables_dir, figures_dir = resolve_path(config["output"]["tables_dir"]), resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    imp_rows, action_rows = [], []
    first_expl = None
    for seed in POLICY_SEEDS:
        model = train_or_load(config, "main", seed, timesteps)   # loads the saved Step-10 model
        states, actions, glucose, names = _collect_policy_states(model, config, ppo_policy(model, config), 120, 9_000_000)
        rng = np.random.default_rng(seed)
        q = rng.choice(len(states), min(N_POLICY_QUERY_STATES, len(states)), replace=False)
        bg = states[rng.choice(len(states), min(50, len(states)), replace=False)]
        logger.info("PPO seed %d: explaining %d visited test-patient states (permutation SHAP)...", seed, len(q))
        explainer = shap.explainers.Permutation(_policy_action_probs_fn(model, mean, sd), bg, feature_names=names)
        expl = explainer(states[q], max_evals=2 * len(names) + 1 if 2 * len(names) + 1 > 500 else 500)
        if first_expl is None:
            first_expl = (expl, actions[q])
        chosen = actions[q]
        vals = np.abs(expl.values[np.arange(len(q)), :, chosen])        # attribution toward the CHOSEN action
        for f, v in zip(names, vals.mean(axis=0)):
            imp_rows.append({"seed": seed, "feature": f, "group": _feature_group(f), "mean_abs_shap_chosen_action": v})
        bands = pd.cut(glucose, GLUCOSE_BINS, labels=GLUCOSE_BIN_LABELS, right=False)
        for band, a in zip(bands, actions):
            action_rows.append({"seed": seed, "observed_glucose_band": band, "action": ACTION_NAMES[a]})

    imp = pd.DataFrame(imp_rows)
    feat = (imp.groupby(["feature", "group"])["mean_abs_shap_chosen_action"].agg(["mean", "std"]).reset_index()
            .sort_values("mean", ascending=False))
    feat["share_of_total"] = feat["mean"] / feat["mean"].sum()
    feat.to_csv(tables_dir / "stage11_rev_policy_shap_importance.csv", index=False)
    per_seed_group = imp.groupby(["seed", "group"])["mean_abs_shap_chosen_action"].sum()
    group = (per_seed_group / per_seed_group.groupby(level=0).transform("sum")).groupby(level=1).agg(["mean", "std"])
    group.columns = ["share_of_attribution_mean", "share_sd_across_seeds"]
    group = group.sort_values("share_of_attribution_mean", ascending=False).reset_index()
    group.to_csv(tables_dir / "stage11_rev_policy_shap_group_shares.csv", index=False)
    for _, r in group.iterrows():
        logger.info("Policy attribution share -- %-62s %.1f%% (SD %.1f)", r["group"], 100 * r["share_of_attribution_mean"], 100 * r["share_sd_across_seeds"])
    top = feat.head(5)
    logger.info("Top policy features: %s", ", ".join(f"{f} ({100*sh:.1f}%)" for f, sh in zip(top["feature"], top["share_of_total"])))

    act = pd.DataFrame(action_rows)
    table = pd.crosstab(act["observed_glucose_band"], act["action"], normalize="index").reindex(GLUCOSE_BIN_LABELS)
    table["n_decisions"] = act.groupby("observed_glucose_band", observed=False).size().reindex(GLUCOSE_BIN_LABELS).values
    table.round(4).to_csv(tables_dir / "stage11_rev_policy_action_by_glucose.csv")
    logger.info("Action choice by observed glucose band (rows sum to 1):\n%s", table.round(2).to_string())

    # Figures
    t = feat.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(t["feature"], t["mean"], xerr=t["std"].fillna(0), color="#4C72B0", capsize=3)
    ax.set_xlabel("mean |SHAP| toward the chosen action (error bars: SD across PPO seeds)")
    ax.set_title("PPO policy -- global feature attribution\n(held-out test patients; simulation-based, association only)", fontsize=10)
    fig.tight_layout(); fig.savefig(figures_dir / "stage11_rev_policy_global_importance.png", dpi=150); plt.close(fig)

    cols = [ACTION_NAMES[a] for a in ACTION_NAMES if ACTION_NAMES[a] in table.columns]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    table[cols].plot(kind="bar", stacked=True, ax=ax, colormap="tab10", width=0.8)
    ax.set_xlabel("Observed glucose (mg/dL)"); ax.set_ylabel("Share of decisions")
    ax.set_title("PPO action choice by observed glucose band (simulation)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1)); plt.xticks(rotation=0)
    fig.tight_layout(); fig.savefig(figures_dir / "stage11_rev_policy_action_by_glucose.png", dpi=150); plt.close(fig)

    if first_expl is not None:
        save_policy_explanation_plot(first_expl[0][:3], list(first_expl[1][:3]), config)
    return group


def save_policy_explanation_plot(explanation: shap.Explanation, query_actions: list[int], config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    for i, action in enumerate(query_actions):
        single = shap.Explanation(values=explanation.values[i, :, action], base_values=explanation.base_values[i, action],
                                  data=explanation.data[i], feature_names=explanation.feature_names)
        plt.figure(figsize=(8, 6))
        shap.plots.bar(single, max_display=10, show=False)
        plt.title(f"PPO chose '{ACTION_NAMES[action]}' (example state {i+1})\n"
                  f"Feature attribution toward this action's probability -- SIMULATION-BASED, association only", fontsize=10)
        plt.tight_layout()
        plt.savefig(figures_dir / f"stage11_shap_policy_action_query{i+1}.png", dpi=150, bbox_inches="tight")
        plt.close()
    logger.info("Saved %d example PPO decision explanation plots.", len(query_actions))


# =============================================================================
# Main
# =============================================================================

def run_shap_explainability(config: dict[str, Any] | None = None, timesteps: int | None = None) -> None:
    if config is None:
        config = load_config()
    set_global_seed(config["random_seed"])

    logger.info("=== 1) Explaining Stage 8 risk model ===")
    explanation, model, data, pso_features, pso_idx = explain_risk_model(config)
    save_risk_model_plots(explanation, config)
    save_feature_importance_table(explanation, data["component_map"], config)

    logger.info("=== 2) Validating PSO feature selection against independent SHAP ranking ===")
    validate_pso_selection_against_shap(config, pso_features, type(model).__name__)

    logger.info("=== 3) Digital-twin transition model: rule-based, not a fitted model -- see module docstring ===")

    logger.info("=== 4) Explaining PPO policy decisions (revised policies, %d seeds) ===", len(POLICY_SEEDS))
    explain_ppo_policy(config, timesteps)

    logger.info("=== Reminder: every result above describes MODEL-OUTPUT ASSOCIATION, not causal treatment effect. ===")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=None, help="PPO budget of the Step-10 models to explain (default: config)")
    args = ap.parse_args()
    cfg = load_config()
    run_shap_explainability(cfg, args.timesteps)


if __name__ == "__main__":
    main()