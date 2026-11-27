"""
Phase 9 (digital_twin.py) for SMART-OPRL -- REVISED after peer review.

A transparent, Gymnasium-compatible digital-twin environment for T2DM
treatment-decision simulation.

===============================================================================
WHAT CHANGED IN THIS REVISION (and why) -- reviewer comments 4, 5, 6, 7, 9
===============================================================================
The original twin rewarded a drop in PREDICTED READMISSION RISK. Diagnosis on
the original environment showed this reward could be "gamed":
  (a) the monitoring action cleared "*_missing" flags and reset
      "hours_since_*" clocks, which the risk model weighted heavily, so
      monitoring lowered predicted risk without changing the patient at all;
  (b) the risk model's glucose coefficient was negative, so lowering glucose
      (intensification) RAISED the predicted risk and was punished.
Together these explain why PPO chose "monitoring" ~99-100% of the time and
why SHAP was dominated by recency/missingness features.

This revision:
  1. Makes GLYCEMIC CONTROL the primary reward: a penalty that grows with the
     distance of (true) glucose from the ADA inpatient target range
     (140-180 mg/dL; configurable), plus safety-constraint penalties for
     hypoglycaemia (<70) and severe hyperglycaemia (>250).
  2. Keeps readmission risk only as a SMALL secondary term, from a risk model
     that (i) EXCLUDES all missingness / recency / observation-count features
     (so it cannot be moved by monitoring), and (ii) is trained WITHOUT class
     weights so its probabilities are calibrated in the large. This model is
     evaluated on its own (val/test AUC, Brier, calibration) -- comment 7.
  3. Models glucose with an explicit, documented treatment-response model:
     a per-patient treatment-intensity level L (relative to the patient's
     pre-admission regimen) scales the glucose equilibrium by
     (1 - effect_fraction_per_level)^L, i.e. ~15% lower per level of
     intensification (higher per level of de-intensification); glucose
     mean-reverts to that equilibrium with proportional day-to-day noise. HbA1c follows mean glucose slowly
     (ADAG relation, ~90-day time constant). Effect sizes are configurable
     and must be varied in a sensitivity analysis (comment 4).
  4. Gives MONITORING a genuine but honest role: it buys information. The
     agent observes glucose with measurement noise; a monitoring step makes
     the next observation much more precise. It never changes physiology or
     risk.
  5. Logs every safety-violation TYPE separately (hypoglycaemia, severe
     hyperglycaemia, risk spike, consecutive changes) -- comment 5.
  6. Removes early termination on violations. With a cost-style reward,
     ending the episode early stops further penalties, which can perversely
     reward reaching a violation; episodes now always run their full length.
  7. Always includes the core glycaemic features (glucose, HbA1c, creatinine)
     in the state, even if PSO did not select them -- a glucose-control
     simulator cannot omit glucose. (On full MIMIC-IV, PSO did not select
     lab_glucose_serum_last or lab_hba1c_last.)

===============================================================================
EMPIRICAL vs ESTIMATED vs ASSUMED vs SYNTHETIC (must stay separate in the paper)
===============================================================================
  1. EMPIRICAL: initial states are real first-admission states of patients in
     the chosen split (only patients with an observed serum glucose).
  2. ESTIMATED: the secondary risk model is fit on MIMIC-IV training data.
  3. ASSUMED: the glucose / HbA1c response model and its parameters
     (config `twin:` section). These are literature-informed assumptions,
     NOT causal estimates, and are varied in sensitivity analyses.
  4. SYNTHETIC: every trajectory beyond the starting state.

Action space (abstract categories, NOT medication doses):
    0 = No treatment change
    1 = Treatment intensification     (L -> L+1, bounded)
    2 = Treatment de-intensification  (L -> L-1, bounded)
    3 = Monitoring adjustment         (more frequent glucose measurement)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed
from src.pso_feature_selection import load_modeling_data

logger = get_logger(__name__)

ACTION_NAMES = {0: "No treatment change", 1: "Treatment intensification",
                2: "Treatment de-intensification", 3: "Monitoring adjustment"}
EPISODE_LENGTH = 10   # steps per episode
STEP_HOURS = 24.0     # each simulated step represents ~1 day

GLUCOSE_FEATURE = "lab_glucose_serum_last"
HBA1C_FEATURE = "lab_hba1c_last"
CORE_FEATURES = [GLUCOSE_FEATURE, HBA1C_FEATURE, "lab_creatinine_last"]
GLUCOSE_CLOCK_FEATURE = "hours_since_lab_glucose_serum"
TREATMENT_LEVEL_FEATURE = "sim_treatment_level"   # appended simulator variables (not MIMIC features)
CONSEC_FEATURE = "sim_consecutive_changes"        # needed so the consecutive-change constraint is observable (Markov state)
MONITORED_FEATURE = "sim_last_reading_monitored"  # 1 if the current glucose reading came from a monitoring step
ADMISSION_GLUCOSE_FEATURE = "sim_admission_glucose"  # glucose reading at admission (episode start), kept for the episode
SIM_FEATURES = [TREATMENT_LEVEL_FEATURE, CONSEC_FEATURE, MONITORED_FEATURE, ADMISSION_GLUCOSE_FEATURE]
# Bump whenever the environment's state/dynamics change, so saved policies trained
# on an older environment are never re-used (included in the model fingerprint).
ENV_VERSION = "2026-11-21b-admission-glucose"

# Defaults for the `twin:` config section (all overridable in config.yaml).
TWIN_DEFAULTS = {
    "target_low_mg_dl": 140.0,          # ADA inpatient target range
    "target_high_mg_dl": 180.0,
    "effect_fraction_per_level": 0.15,  # each intensity level lowers the glucose equilibrium by 15% (ASSUMPTION)
    "effect_multiplier": 1.0,           # sensitivity-analysis knob (x0.5, x1, x1.5, x2)
    "min_level": -2,
    "max_level": 3,
    "mean_reversion_per_day": 0.5,      # fraction of the gap to equilibrium closed per day
    "glucose_noise_cv": 0.15,           # true day-to-day variability (coefficient of variation)
    "obs_noise_sd_unmonitored": 25.0,   # measurement/observation noise without monitoring
    "obs_noise_sd_monitored": 5.0,      # after a monitoring step
    "hba1c_time_constant_days": 90.0,
    "glucose_floor_mg_dl": 40.0,
    "initial_glucose_observed_only": True,
    # REVISION (fairness): demographic / socio-economic attributes are excluded
    # from the policy state. They play no role in the simulated dynamics, so any
    # dependence of the policy on them would be spurious, and treatment
    # recommendations must not vary by race, sex or insurance at equal clinical state.
    "exclude_from_state_prefixes": ["race__", "gender__", "insurance__", "marital_status__"],
}
REWARD_DEFAULTS = {
    "glycemic": 1.0,              # per 50 mg/dL outside the target range
    "risk_improvement": 5.0,      # secondary: x (risk_before - risk_after)
    "treatment_change": 0.1,      # burden of any regimen change
    "monitoring_cost": 0.05,      # burden of extra monitoring
}

_SHARED_CACHE: dict[Any, dict[str, Any]] = {}


def _is_observation_process_feature(name: str) -> bool:
    """Features that describe HOW OFTEN / HOW RECENTLY something was measured,
    not the patient's physiology. Excluded from the twin's risk model."""
    return name.endswith("_missing") or name.startswith("hours_since_") or (
        name.startswith("n_") and name.endswith("_in_window"))


def _shared_setup(config: dict[str, Any]) -> dict[str, Any]:
    """Loads modeling data and fits the twin's secondary risk model ONCE per
    process (environments are constructed many times during evaluation)."""
    tables_dir = resolve_path(config["output"]["tables_dir"])
    sel_path = tables_dir / "stage7_pso_selected_features.csv"
    excl = tuple((config.get("twin") or {}).get("exclude_from_state_prefixes", TWIN_DEFAULTS["exclude_from_state_prefixes"]))
    key = (str(resolve_path(config["data"]["processed_dir"])), str(config.get("label")),
           str(config.get("cohort_definition")), sel_path.stat().st_mtime if sel_path.exists() else 0, excl)
    if key in _SHARED_CACHE:
        return _SHARED_CACHE[key]

    data = load_modeling_data(config)
    selected_df = pd.read_csv(sel_path)
    pso_set = set(selected_df.loc[selected_df["selected"] == 1, "feature"])
    full_names = list(data["feature_names"])
    missing_core = [f for f in CORE_FEATURES if f not in full_names]
    if missing_core:
        raise ValueError(f"Core glycaemic features missing from the feature table: {missing_core}")
    forced = [f for f in CORE_FEATURES if f not in pso_set]
    excluded = [f for f in full_names if f in pso_set and f.startswith(excl)]
    state_features = [f for f in full_names if (f in pso_set or f in CORE_FEATURES) and not f.startswith(excl)]
    if excluded:
        logger.info("Demographic/socio-economic features excluded from the twin/policy state (%d): %s", len(excluded), excluded)
    if forced:
        logger.info("Core glycaemic features added to the twin state (not PSO-selected): %s", forced)

    risk_features = [f for f in state_features if not _is_observation_process_feature(f)]
    risk_full_idx = np.array([full_names.index(f) for f in risk_features])

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    risk_model = LogisticRegression(max_iter=2000, C=0.1)   # NO class weights -> calibrated in the large
    risk_model.fit(data["X_train"][:, risk_full_idx], data["y_train"])

    eval_rows = []
    for sp in ("train", "val", "test"):
        y = data[f"y_{sp}"]
        p = risk_model.predict_proba(data[f"X_{sp}"][:, risk_full_idx])[:, 1]
        eval_rows.append({"split": sp, "n_rows": len(y), "n_positive": int(y.sum()),
                          "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
                          "brier": brier_score_loss(y, p), "mean_predicted_risk": float(p.mean()),
                          "observed_rate": float(y.mean()), "n_features": len(risk_features)})
    coef_df = pd.DataFrame({"feature": risk_features, "coefficient_per_sd": risk_model.coef_[0]}
                           ).sort_values("coefficient_per_sd", key=np.abs, ascending=False)
    try:
        tables_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(eval_rows).to_csv(tables_dir / "stage9_twin_risk_model_evaluation.csv", index=False)
        coef_df.to_csv(tables_dir / "stage9_twin_risk_model_coefficients.csv", index=False)
    except OSError:
        pass
    ev = {r["split"]: r for r in eval_rows}
    logger.info("Twin secondary risk model (%d physiological/context features, no observation-process features): "
                "val AUC=%.3f, test AUC=%.3f; test mean predicted=%.3f vs observed=%.3f",
                len(risk_features), ev["val"]["auc"], ev["test"]["auc"],
                ev["test"]["mean_predicted_risk"], ev["test"]["observed_rate"])
    for f in (GLUCOSE_FEATURE, HBA1C_FEATURE):
        if f in risk_features:
            logger.info("  risk-model coefficient for %s: %+.4f per SD", f, float(coef_df.set_index("feature").loc[f, "coefficient_per_sd"]))

    shared = {"data": data, "state_features": state_features, "risk_features": risk_features,
              "risk_full_idx": risk_full_idx, "risk_model": risk_model, "forced_core": forced}
    _SHARED_CACHE[key] = shared
    return shared


class DiabetesDigitalTwinEnv(gym.Env):
    """MIMIC-IV-informed digital twin for T2DM treatment-decision simulation.
    Reports simulation-based results only (see module docstring)."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any] | None = None, split: str = "train", seed: int | None = None):
        super().__init__()
        if config is None:
            config = load_config()
        self.config = config
        self.split = split
        self.tw = {**TWIN_DEFAULTS, **(config.get("twin") or {})}
        self.rw = {**REWARD_DEFAULTS, **(config.get("reward_weights") or {})}

        sh = _shared_setup(config)
        data = sh["data"]
        full_names = list(data["feature_names"])
        self._mimic_features = sh["state_features"]
        self.feature_names = self._mimic_features + SIM_FEATURES   # observation dims, in order
        self.n_features = len(self.feature_names)
        self._feature_idx = {f: i for i, f in enumerate(self.feature_names)}
        self._g = self._feature_idx[GLUCOSE_FEATURE]
        self._a1c = self._feature_idx[HBA1C_FEATURE]
        self._lvl = self._feature_idx[TREATMENT_LEVEL_FEATURE]
        self._consec_i = self._feature_idx[CONSEC_FEATURE]
        self._mon_i = self._feature_idx[MONITORED_FEATURE]
        self._adm_g = self._feature_idx[ADMISSION_GLUCOSE_FEATURE]
        self._gclock = self._feature_idx.get(GLUCOSE_CLOCK_FEATURE)
        self._clock_idx = np.array([i for f, i in self._feature_idx.items() if f.startswith("hours_since_") and f != GLUCOSE_CLOCK_FEATURE], dtype=int)

        if f"X_{split}_raw" not in data:
            raise ValueError(f"Unknown split '{split}'; expected one of train/val/test.")
        state_full_idx = [full_names.index(f) for f in self._mimic_features]
        X_raw = data[f"X_{split}_raw"][:, state_full_idx]
        X_raw = np.column_stack([X_raw, np.zeros((len(X_raw), len(SIM_FEATURES)))])   # simulator variables start at 0
        X_raw[:, self._adm_g] = X_raw[:, self._g]     # admission glucose = the admission reading (noise added at reset)

        # Initial states: each patient's EARLIEST admission in this split.
        df = pd.DataFrame({"subject_id": data[f"subject_id_{split}"], "admittime": data[f"admittime_{split}"],
                           "row": np.arange(len(X_raw))})
        if self.tw["initial_glucose_observed_only"] and "lab_glucose_serum_missing" in full_names:
            observed = data[f"X_{split}_raw"][:, full_names.index("lab_glucose_serum_missing")] == 0
            df = df[observed]
        first_rows = df.sort_values("admittime").groupby("subject_id").first()["row"].values
        self._initial_state_pool = X_raw[first_rows].astype(np.float64)

        # Observation bounds: empirical range with generous padding.
        mean, std = X_raw.mean(axis=0), np.maximum(X_raw.std(axis=0), 1e-6)
        low = np.minimum(mean - 6 * std, X_raw.min(axis=0) - np.maximum(3.0, 3 * std))
        high = np.maximum(mean + 6 * std, X_raw.max(axis=0) + np.maximum(3.0, 3 * std))
        low[self._g], high[self._g] = 0.0, max(high[self._g], 800.0)
        low[self._lvl], high[self._lvl] = self.tw["min_level"], self.tw["max_level"]
        low[self._consec_i], high[self._consec_i] = 0.0, float(EPISODE_LENGTH)
        low[self._mon_i], high[self._mon_i] = 0.0, 1.0
        low[self._adm_g], high[self._adm_g] = low[self._g], high[self._g]
        self._obs_low, self._obs_high = low.astype(np.float32), high.astype(np.float32)
        self.observation_space = spaces.Box(low=self._obs_low, high=self._obs_high, dtype=np.float32)
        self.action_space = spaces.Discrete(4)

        # Fast linear risk scoring: risk = sigmoid(b + sum_j w_j * (x_j - mu_j) / s_j)
        scaler, imputer = data["scaler"], data["imputer"]
        rf_idx_full = sh["risk_full_idx"]
        rf_idx_state = np.array([self._feature_idx[f] for f in sh["risk_features"]])
        self._risk_state_idx = rf_idx_state
        self._risk_w = sh["risk_model"].coef_[0] / scaler.scale_[rf_idx_full]
        self._risk_b = sh["risk_model"].intercept_[0] - float(np.sum(self._risk_w * scaler.mean_[rf_idx_full]))

        safety = config["safety"]
        self._hypo = safety["hypoglycemia_glucose_threshold_mg_dl"]
        self._severe_hyper = safety["hyperglycemia_glucose_threshold_mg_dl"]
        self._max_risk_increase = safety["max_risk_increase_per_step"]
        self._max_consecutive_changes = safety["max_consecutive_treatment_changes"]
        self._violation_penalty = safety["safety_violation_penalty"]

        self._rng = np.random.default_rng(seed)
        self.state: np.ndarray | None = None          # what the agent observes
        self.true_state: np.ndarray | None = None     # physiological truth
        self.step_count = 0
        self._consecutive_changes = 0
        self._last_risk: float | None = None
        self.history: list[dict[str, Any]] = []
        logger.debug("Twin '%s': %d initial states, %d observation dims.", split, len(self._initial_state_pool), self.n_features)

    # ------------------------------------------------------------------
    def _risk_score(self, state: np.ndarray) -> float:
        z = self._risk_b + float(np.dot(self._risk_w, state[self._risk_state_idx]))
        return float(1.0 / (1.0 + np.exp(-z)))

    def _observe(self, true_state: np.ndarray, monitored: bool) -> np.ndarray:
        obs = true_state.copy()
        sd = self.tw["obs_noise_sd_monitored"] if monitored else self.tw["obs_noise_sd_unmonitored"]
        obs[self._g] = max(self.tw["glucose_floor_mg_dl"], true_state[self._g] + self._rng.normal(0, sd))
        return np.clip(obs, self._obs_low, self._obs_high)

    def _scenario_pool(self, scenario: str | None) -> np.ndarray:
        pool = self._initial_state_pool
        if scenario is None:
            return pool
        g = pool[:, self._g]
        sel = {"hyperglycemic": g > 200, "in_range": (g >= 140) & (g <= 180),
               "low_normal": g < 110}.get(scenario)
        if sel is None:
            raise ValueError(f"Unknown scenario '{scenario}'")
        if sel.sum() == 0:
            raise ValueError(f"No initial states match scenario '{scenario}' in split '{self.split}'.")
        return pool[sel]

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        pool = self._scenario_pool(options.get("scenario"))
        self.true_state = pool[self._rng.integers(0, len(pool))].copy()
        self.true_state[self._lvl] = float(options.get("initial_level", 0))
        self._g0 = float(self.true_state[self._g])     # patient's glucose on the pre-admission regimen
        self.step_count = 0
        self._consecutive_changes = 0
        self._last_risk = self._risk_score(self.true_state)
        self.state = self._observe(self.true_state, monitored=False)
        # REVISION: the admission glucose reading stays in the state for the whole
        # episode. The patient's baseline glucose sets where glucose drifts back to,
        # so without it the policy has to infer the baseline from proxies.
        self.true_state[self._adm_g] = self.state[self._g]
        self.state[self._adm_g] = self.state[self._g]
        self.history = [{"step": 0, "state": self.state.copy(), "glucose_true": self._g0, "action": None,
                         "reward": None, "risk": self._last_risk, "safety_violation": False}]
        return self.state.astype(np.float32), {"risk": self._last_risk, "glucose_true": self._g0}

    def step(self, action: int):
        if self.true_state is None:
            raise RuntimeError("Call reset() before step().")
        action = int(action)
        prev = self.true_state
        new = self._step_dynamics(prev, action)
        risk_before, risk_after = self._last_risk, self._risk_score(new)
        self._last_risk = risk_after

        reward, info = self._compute_reward(prev, new, action, risk_before, risk_after)
        if action in (1, 2):
            self._consecutive_changes += 1
        else:
            self._consecutive_changes = 0

        new[self._consec_i] = float(self._consecutive_changes)
        new[self._mon_i] = 1.0 if action == 3 else 0.0
        self.true_state = new
        self.state = self._observe(new, monitored=(action == 3))
        self.step_count += 1
        terminated = False                         # no early termination (see module docstring, item 6)
        truncated = self.step_count >= EPISODE_LENGTH
        self.history.append({"step": self.step_count, "state": self.state.copy(), "glucose_true": float(new[self._g]),
                             "action": action, "action_name": ACTION_NAMES[action], "reward": reward,
                             "risk": risk_after, **info})
        info = {"risk": risk_after, "risk_before": risk_before, **info}
        return self.state.astype(np.float32), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def _step_dynamics(self, s: np.ndarray, action: int) -> np.ndarray:
        tw, new = self.tw, s.copy()
        if action == 1:
            new[self._lvl] = min(tw["max_level"], s[self._lvl] + 1)
        elif action == 2:
            new[self._lvl] = max(tw["min_level"], s[self._lvl] - 1)

        frac = min(0.9, tw["effect_fraction_per_level"] * tw["effect_multiplier"])
        g_eq = max(tw["glucose_floor_mg_dl"], self._g0 * (1.0 - frac) ** new[self._lvl])
        g = (s[self._g] + tw["mean_reversion_per_day"] * (g_eq - s[self._g])
             + self._rng.normal(0, tw["glucose_noise_cv"] * max(s[self._g], 1.0)))
        new[self._g] = max(tw["glucose_floor_mg_dl"], g)

        a1c_eq = (new[self._g] + 46.7) / 28.7      # ADAG: eAG = 28.7*A1c - 46.7
        new[self._a1c] = s[self._a1c] + (a1c_eq - s[self._a1c]) / tw["hba1c_time_constant_days"]

        if len(self._clock_idx):
            new[self._clock_idx] = s[self._clock_idx] + STEP_HOURS
        if self._gclock is not None:
            new[self._gclock] = 0.0 if action == 3 else s[self._gclock] + STEP_HOURS
        return np.clip(new, self._obs_low.astype(np.float64), self._obs_high.astype(np.float64))

    def _compute_reward(self, s: np.ndarray, new: np.ndarray, action: int,
                        risk_before: float, risk_after: float) -> tuple[float, dict[str, Any]]:
        rw, tw = self.rw, self.tw
        g = float(new[self._g])
        dist = max(0.0, tw["target_low_mg_dl"] - g) + max(0.0, g - tw["target_high_mg_dl"])
        r_glyc = -rw["glycemic"] * dist / 50.0
        r_risk = rw["risk_improvement"] * (risk_before - risk_after)
        r_change = -rw["treatment_change"] if action in (1, 2) else 0.0
        r_monitor = -rw["monitoring_cost"] if action == 3 else 0.0

        v_hypo = g < self._hypo
        v_hyper = g > self._severe_hyper
        v_spike = (risk_after - risk_before) > self._max_risk_increase
        v_consec = action in (1, 2) and (self._consecutive_changes + 1) > self._max_consecutive_changes
        n_viol = int(v_hypo) + int(v_hyper) + int(v_spike) + int(v_consec)
        penalty = self._violation_penalty * n_viol        # config value is negative (e.g. -5)

        total = r_glyc + r_risk + r_change + r_monitor + penalty
        info = {"safety_violation": n_viol > 0, "violation_hypoglycemia": v_hypo,
                "violation_severe_hyperglycemia": v_hyper, "violation_risk_spike": v_spike,
                "violation_consecutive_changes": v_consec, "glucose_true": g,
                "in_target_range": tw["target_low_mg_dl"] <= g <= tw["target_high_mg_dl"],
                "treatment_level": float(new[self._lvl]),
                "reward_glycemic": r_glyc, "reward_risk": r_risk, "reward_treatment_change": r_change,
                "reward_monitoring_cost": r_monitor, "reward_safety_penalty": penalty}
        return float(total), info


# =============================================================================
# Transparent baseline policies (used in Phase 10 comparisons)
# =============================================================================

def rule_based_policy(env: DiabetesDigitalTwinEnv, state: np.ndarray) -> int:
    """Guideline-style titration on the OBSERVED glucose: intensify above the
    target range, de-intensify when approaching hypoglycaemia, else hold."""
    g = float(state[env._g])
    if env._consecutive_changes >= env._max_consecutive_changes:
        return 0          # respect the titration-frequency safety rule
    if g > env.tw["target_high_mg_dl"]:
        return 1
    if g < 100.0:
        return 2
    return 0


def always_monitor_policy(env: DiabetesDigitalTwinEnv, state: np.ndarray) -> int:
    return 3


def no_change_policy(env: DiabetesDigitalTwinEnv, state: np.ndarray) -> int:
    return 0


def random_policy(env: DiabetesDigitalTwinEnv, state: np.ndarray) -> int:
    return int(env._rng.integers(0, 4))


# =============================================================================
# Self-test: every fixed policy on the training split
# =============================================================================

def summarize_policy(env: DiabetesDigitalTwinEnv, policy_fn, n_episodes: int = 200, seed: int = 0,
                     scenario: str | None = None) -> dict[str, Any]:
    rows = []
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed * 100_000 + ep, options={"scenario": scenario} if scenario else None)
        done, ep_r = False, 0.0
        while not done:
            a = policy_fn(env, state)
            state, r, term, trunc, info = env.step(a)
            ep_r += r
            rows.append({"action": a, **{k: info[k] for k in ("in_target_range", "violation_hypoglycemia",
                         "violation_severe_hyperglycemia", "violation_risk_spike", "violation_consecutive_changes",
                         "safety_violation", "glucose_true")}})
            done = term or trunc
        rows[-1]["episode_reward"] = ep_r
    d = pd.DataFrame(rows)
    out = {"mean_episode_reward": d["episode_reward"].mean(), "time_in_range": d["in_target_range"].mean(),
           "hypoglycemia_rate": d["violation_hypoglycemia"].mean(),
           "severe_hyperglycemia_rate": d["violation_severe_hyperglycemia"].mean(),
           "risk_spike_rate": d["violation_risk_spike"].mean(),
           "consecutive_change_rate": d["violation_consecutive_changes"].mean(),
           "any_violation_rate": d["safety_violation"].mean(), "mean_glucose": d["glucose_true"].mean()}
    for a, name in ACTION_NAMES.items():
        out[f"pct_{name}"] = float((d["action"] == a).mean())
    return out


def main() -> None:
    config = load_config()
    set_global_seed(config["random_seed"])
    env = DiabetesDigitalTwinEnv(config, split="train", seed=config["random_seed"])
    logger.info("Environment built: %d observation dims (%d MIMIC features + %d simulator variables), %d initial states.",
                env.n_features, env.n_features - len(SIM_FEATURES), len(SIM_FEATURES), len(env._initial_state_pool))
    g = env._initial_state_pool[:, env._g]
    logger.info("Initial serum glucose: median %.0f mg/dL; %.1f%% >200, %.1f%% in 140-180, %.1f%% <110.",
                np.median(g), 100 * np.mean(g > 200), 100 * np.mean((g >= 140) & (g <= 180)), 100 * np.mean(g < 110))

    from gymnasium.utils.env_checker import check_env
    check_env(env, skip_render_check=True)
    logger.info("Gymnasium env_checker passed.")

    policies = {"No treatment change": no_change_policy, "Always monitor": always_monitor_policy,
                "Guideline rule": rule_based_policy, "Random": random_policy}
    rows = []
    for name, fn in policies.items():
        for scenario in (None, "hyperglycemic", "low_normal"):
            try:
                res = summarize_policy(env, fn, n_episodes=200, scenario=scenario)
            except ValueError:
                continue
            rows.append({"policy": name, "scenario": scenario or "all patients", **res})
            logger.info("%-20s | %-13s | reward=%7.2f | TIR=%.2f | hypo=%.3f | severe-hyper=%.3f",
                        name, scenario or "all patients", res["mean_episode_reward"], res["time_in_range"],
                        res["hypoglycemia_rate"], res["severe_hyperglycemia_rate"])
    tables_dir = resolve_path(config["output"]["tables_dir"])
    pd.DataFrame(rows).to_csv(tables_dir / "stage9_baseline_policies.csv", index=False)
    logger.info("Saved baseline-policy summary to stage9_baseline_policies.csv (SIMULATION ONLY).")


if __name__ == "__main__":
    main()
