"""
Step 10 (rl_experiments.py) for SMART-OPRL -- REVISION after peer review.

One script for every reinforcement-learning experiment the reviewers asked for.
Each part can be run on its own and is RESUMABLE: trained models are saved in
outputs/models/rl_rev/ and re-used if the script is run again.

    python -m src.rl_experiments --part main          # PPO x N seeds vs baselines (+ scenario tests)
    python -m src.rl_experiments --part ablation      # reward-component ablations, MATCHED budget
    python -m src.rl_experiments --part safety_sweep  # vary the safety-penalty weight
    python -m src.rl_experiments --part sensitivity   # vary the assumed treatment-effect size
    python -m src.rl_experiments --part all

Reviewer comments addressed:
    5  safety penalty: multiple seeds + penalty-weight sweep; violation TYPES reported
    6  action diversity: scenario tests where treatment changes are clearly warranted,
       agreement with guideline-style expectations, "always monitor" baseline
    8  ablations at the SAME timestep budget as the main policy
    10 >= 10 training seeds, variability across seeds, paired statistics
    4  sensitivity of conclusions to the assumed treatment-effect size

EVERYTHING HERE IS SIMULATION-BASED POLICY EVALUATION in the MIMIC-IV-informed
digital twin -- not clinical validation. Evaluation uses held-out TEST-split
patients as initial states, and identical episode seeds for every policy
(paired comparison).
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import gymnasium as gym
from stable_baselines3 import PPO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed
from src.digital_twin import ENV_VERSION
from src.digital_twin import (ACTION_NAMES, DiabetesDigitalTwinEnv, always_monitor_policy,
                              no_change_policy, random_policy, rule_based_policy)

logger = get_logger(__name__)

DEFAULTS = {
    "main_seeds": list(range(10)),        # comment 10: >= 10 independent training seeds
    "ablation_seeds": [0, 1, 2, 3, 4],
    "sweep_seeds": [0, 1, 2],
    "eval_split": "test",
    "eval_episodes": 300,
    "safety_penalties": [0.0, -1.0, -2.0, -5.0, -10.0],
    "effect_multipliers": [0.5, 1.0, 1.5, 2.0],
}
EVAL_EPISODE_SEED_BASE = 7_000_000        # same episode seeds for every policy -> paired comparison
SCENARIOS = ["hyperglycemic", "in_range", "low_normal"]


# =============================================================================
# Training
# =============================================================================

def _models_dir(config: dict[str, Any]) -> Path:
    d = resolve_path(config["output"]["models_dir"]) / "rl_rev"
    d.mkdir(parents=True, exist_ok=True)
    return d


class NormalizedObs(gym.ObservationWrapper):
    """Fixed observation scaling for the neural policy: (obs - mean) / sd,
    with mean/sd from the TRAINING-split initial states (never from val/test),
    clipped to [-10, 10]. The raw twin features have very different scales
    (glucose ~150, hour counters in the thousands), which otherwise hampers
    PPO. Fixed (not running) statistics keep the policy reproducible."""

    def __init__(self, env, mean, sd):
        super().__init__(env)
        self.mean, self.sd = mean, sd
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=env.observation_space.shape, dtype=np.float32)

    def observation(self, obs):
        return np.clip((obs - self.mean) / self.sd, -10, 10).astype(np.float32)


_OBS_STATS: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def obs_stats(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    key = "stats"
    if key not in _OBS_STATS:
        env = DiabetesDigitalTwinEnv(config, split="train", seed=0)
        pool = env._initial_state_pool
        mean = pool.mean(axis=0)
        sd = np.maximum(pool.std(axis=0), 1e-3)
        for i in (env._lvl, env._consec_i, env._mon_i):
            mean[i], sd[i] = 0.0, 1.0     # simulator variables are already on small integer scales
        _OBS_STATS[key] = (mean.astype(np.float32), sd.astype(np.float32))
    return _OBS_STATS[key]


def train_or_load(config: dict[str, Any], tag: str, seed: int, timesteps: int, retrain: bool = False) -> PPO:
    import hashlib, json
    # Hash everything that changes what is learned: PPO hyperparameters AND the
    # environment definition (twin, reward, safety), so a changed environment
    # can never silently re-use a model trained on an older one.
    spec = {"ppo": {k: config["ppo"][k] for k in sorted(config["ppo"]) if k != "total_timesteps"},
            "twin": config.get("twin"), "reward_weights": config.get("reward_weights"), "safety": config.get("safety"),
            "env_version": ENV_VERSION}
    hp = hashlib.md5(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:6]
    path = _models_dir(config) / f"{tag}_t{timesteps}_h{hp}_seed{seed}.zip"   # budget + hyperparameters in the name
    if path.exists() and not retrain:
        logger.info("Loading existing model %s", path.name)
        return PPO.load(str(path))
    set_global_seed(seed)
    p = config["ppo"]
    mean, sd = obs_stats(config)
    env = NormalizedObs(DiabetesDigitalTwinEnv(config, split="train", seed=seed), mean, sd)
    model = PPO(p["policy"], env, learning_rate=p["learning_rate"], n_steps=p["n_steps"],
                batch_size=p["batch_size"], n_epochs=p["n_epochs"], gamma=p["gamma"],
                gae_lambda=p["gae_lambda"], clip_range=p["clip_range"], ent_coef=p["ent_coef"],
                vf_coef=p["vf_coef"], max_grad_norm=p["max_grad_norm"], seed=seed, verbose=0)
    logger.info("Training %s seed %d for %d timesteps...", tag, seed, timesteps)
    model.learn(total_timesteps=timesteps, progress_bar=False)
    model.save(str(path))
    return model


def ppo_policy(model: PPO, config: dict[str, Any] | None = None) -> Callable:
    mean, sd = obs_stats(config or load_config())
    def fn(env, state):
        a, _ = model.predict(np.clip((state - mean) / sd, -10, 10).astype(np.float32), deterministic=True)
        return int(a)
    return fn


# =============================================================================
# Evaluation
# =============================================================================

def evaluate(policy_fn: Callable, config: dict[str, Any], split: str, n_episodes: int,
             scenario: str | None = None, env_seed: int = 0) -> dict[str, float]:
    env = DiabetesDigitalTwinEnv(config, split=split, seed=env_seed)
    g_hi, g_lo = env.tw["target_high_mg_dl"], 100.0
    steps, ep_rewards, risk_changes = [], [], []
    for ep in range(n_episodes):
        opts = {"scenario": scenario} if scenario else None
        state, info = env.reset(seed=EVAL_EPISODE_SEED_BASE + ep, options=opts)
        risk0, total, done = info["risk"], 0.0, False
        while not done:
            g_obs = float(state[env._g])
            a = policy_fn(env, state)
            state, r, term, trunc, info = env.step(a)
            total += r
            steps.append((a, g_obs, info["in_target_range"], info["violation_hypoglycemia"],
                          info["violation_severe_hyperglycemia"], info["violation_risk_spike"],
                          info["violation_consecutive_changes"], info["safety_violation"], info["glucose_true"]))
            done = term or trunc
        ep_rewards.append(total)
        risk_changes.append(risk0 - info["risk"])
    d = pd.DataFrame(steps, columns=["a", "g_obs", "tir", "hypo", "hyper", "spike", "consec", "any", "g"])
    high, low = d["g_obs"] > g_hi, d["g_obs"] < g_lo
    out = {"mean_episode_reward": float(np.mean(ep_rewards)), "time_in_range": d["tir"].mean(),
           "hypoglycemia_rate": d["hypo"].mean(), "severe_hyperglycemia_rate": d["hyper"].mean(),
           "risk_spike_rate": d["spike"].mean(), "consecutive_change_rate": d["consec"].mean(),
           "any_violation_rate": d["any"].mean(), "mean_glucose": d["g"].mean(),
           "mean_risk_reduction": float(np.mean(risk_changes)),
           # agreement with guideline-style expectations (comment 6)
           "intensify_when_glucose_above_180": float((d.loc[high, "a"] == 1).mean()) if high.any() else np.nan,
           "deintensify_when_glucose_below_100": float((d.loc[low, "a"] == 2).mean()) if low.any() else np.nan,
           "intensify_when_glucose_below_100": float((d.loc[low, "a"] == 1).mean()) if low.any() else np.nan}
    for a, name in ACTION_NAMES.items():
        out[f"pct_{name}"] = float((d["a"] == a).mean())
    return out


BASELINES = {"No treatment change": no_change_policy, "Always monitor": always_monitor_policy,
             "Guideline rule": rule_based_policy, "Random": random_policy}
KEY_METRICS = ["mean_episode_reward", "time_in_range", "hypoglycemia_rate", "severe_hyperglycemia_rate",
               "any_violation_rate"]


def _summarize(runs: pd.DataFrame, group: str) -> pd.DataFrame:
    """mean, SD and 95% CI (t-distribution) across training seeds."""
    rows = []
    for name, g in runs.groupby(group, sort=False):
        row = {group: name, "n_seeds": len(g)}
        for c in [c for c in g.columns if c not in (group, "seed", "scenario")]:
            v = g[c].dropna().values.astype(float)
            m = v.mean() if len(v) else np.nan
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            half = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v)) if len(v) > 1 else 0.0
            row.update({c: round(m, 4), f"{c}_sd": round(sd, 4), f"{c}_ci_lo": round(m - half, 4), f"{c}_ci_hi": round(m + half, 4)})
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Parts
# =============================================================================

def part_main(config, opts, timesteps, retrain):
    split, n_ep = opts["eval_split"], opts["eval_episodes"]
    tables = resolve_path(config["output"]["tables_dir"])
    rows, scen_rows = [], []
    for name, fn in BASELINES.items():
        res = evaluate(fn, config, split, n_ep)
        rows.append({"policy": name, "seed": -1, **res})
        for sc in SCENARIOS:
            try:
                scen_rows.append({"policy": name, "seed": -1, "scenario": sc, **evaluate(fn, config, split, n_ep // 2, sc)})
            except ValueError as e:
                logger.warning("Scenario skipped: %s", e)
        logger.info("%-20s reward=%.2f TIR=%.3f hypo=%.4f", name, res["mean_episode_reward"], res["time_in_range"], res["hypoglycemia_rate"])

    for seed in opts["main_seeds"]:
        model = train_or_load(config, "main", seed, timesteps, retrain)
        if seed == opts["main_seeds"][0]:   # keep the legacy filename for SHAP / downstream scripts
            model.save(str(resolve_path(config["output"]["models_dir"]) / "ppo_diabetes_twin.zip"))
        fn = ppo_policy(model, config)
        res = evaluate(fn, config, split, n_ep)
        rows.append({"policy": "PPO", "seed": seed, **res})
        for sc in SCENARIOS:
            try:
                scen_rows.append({"policy": "PPO", "seed": seed, "scenario": sc, **evaluate(fn, config, split, n_ep // 2, sc)})
            except ValueError:
                pass
        logger.info("PPO seed %d: reward=%.2f TIR=%.3f hypo=%.4f | actions: %s", seed, res["mean_episode_reward"],
                    res["time_in_range"], res["hypoglycemia_rate"],
                    ", ".join(f"{ACTION_NAMES[a].split()[-1]}={res[f'pct_{ACTION_NAMES[a]}']:.2f}" for a in ACTION_NAMES))

    runs = pd.DataFrame(rows)
    runs.to_csv(tables / "stage10_rev_runs_per_seed.csv", index=False)
    summary = _summarize(runs.drop(columns=[]), "policy")
    summary.to_csv(tables / "stage10_rev_policy_comparison.csv", index=False)

    # Paired statistics: PPO (per training seed) vs each baseline on identical episodes
    ppo = runs[runs["policy"] == "PPO"]
    stat_rows = []
    for name in BASELINES:
        base = runs[runs["policy"] == name].iloc[0]
        for m in KEY_METRICS:
            diff = ppo[m].values - base[m]
            p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) and len(diff) >= 5 else np.nan
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            stat_rows.append({"comparison": f"PPO vs {name}", "metric": m, "mean_difference": diff.mean(),
                              "ci_lo": diff.mean() - half, "ci_hi": diff.mean() + half, "wilcoxon_p": p,
                              "ppo_better_in_n_seeds": int(np.sum(diff > 0) if m in ("mean_episode_reward", "time_in_range") else np.sum(diff < 0)),
                              "n_seeds": len(diff)})
    st = pd.DataFrame(stat_rows)
    st["wilcoxon_p_holm"] = np.nan
    for m, g in st.groupby("metric"):
        ps = g["wilcoxon_p"].values
        order = np.argsort(ps)
        adj = np.minimum(1, np.maximum.accumulate((len(ps) - np.arange(len(ps))) * ps[order]))
        st.loc[g.index[order], "wilcoxon_p_holm"] = adj
    st.round(5).to_csv(tables / "stage10_rev_paired_statistics.csv", index=False)

    scen = pd.DataFrame(scen_rows)
    scen.to_csv(tables / "stage10_rev_scenarios_per_seed.csv", index=False)
    scen_sum = (scen.groupby(["scenario", "policy"], sort=False)
                [["mean_episode_reward", "time_in_range", "hypoglycemia_rate", "severe_hyperglycemia_rate"]
                 + [f"pct_{n}" for n in ACTION_NAMES.values()]].mean().round(4).reset_index())
    scen_sum.to_csv(tables / "stage10_rev_scenarios.csv", index=False)
    _plot_main(summary, config)
    logger.info("Saved stage10_rev_* tables (SIMULATION-BASED).")
    return summary


def part_tune(config, opts, timesteps, retrain):
    """PPO hyperparameter check on the VALIDATION split only (test untouched):
    training budget x entropy coefficient. Pick the best by validation reward,
    put it in config.yaml (ppo.total_timesteps / ppo.ent_coef), then rerun --part main."""
    grid = opts.get("tune_grid") or [{"total_timesteps": t, "ent_coef": e} for t in (200_000, 1_000_000) for e in (0.0, 0.01)]
    rows = []
    for g in grid:
        cfg = _override(config, {"ppo": {"ent_coef": g["ent_coef"]}})
        for seed in opts["sweep_seeds"]:
            model = train_or_load(cfg, "tune", seed, int(g["total_timesteps"]), retrain)
            res = evaluate(ppo_policy(model, config), config, "val", opts["eval_episodes"])
            rows.append({"setting": f"timesteps={g['total_timesteps']}, ent_coef={g['ent_coef']}", "seed": seed, **res})
            logger.info("tune %s seed %d: VAL reward=%.2f TIR=%.3f hypo=%.4f monitor=%.2f", rows[-1]["setting"], seed,
                        res["mean_episode_reward"], res["time_in_range"], res["hypoglycemia_rate"], res["pct_Monitoring adjustment"])
    rule = evaluate(rule_based_policy, config, "val", opts["eval_episodes"])
    rows.append({"setting": "Guideline rule (reference)", "seed": -1, **rule})
    out = _summarize(pd.DataFrame(rows), "setting")
    out.to_csv(resolve_path(config["output"]["tables_dir"]) / "stage10_rev_tuning_validation.csv", index=False)
    best = out[out["setting"] != "Guideline rule (reference)"].sort_values("mean_episode_reward", ascending=False).iloc[0]
    logger.info("BEST on validation: %s (reward %.2f; guideline rule %.2f)", best["setting"], best["mean_episode_reward"], rule["mean_episode_reward"])
    return out


def part_ablation(config, opts, timesteps, retrain):
    """Comment 8: every variant trained with the SAME timestep budget and seeds as the main policy."""
    variants = {
        "Full reward": {},
        "Without safety penalty": {"safety": {"safety_violation_penalty": 0.0}},
        "Without risk term": {"reward_weights": {"risk_improvement": 0.0}},
        "Without glycaemic term (risk-only, like original design)": {"reward_weights": {"glycemic": 0.0}},
    }
    rows = []
    for vname, override in variants.items():
        cfg = _override(config, override)
        tag = "main" if not override else "abl_" + "".join(ch for ch in vname.lower() if ch.isalnum())[:30]
        for seed in opts["ablation_seeds"]:
            model = train_or_load(cfg, tag, seed, timesteps, retrain)
            # evaluate every variant with the FULL reward definition, so rewards are comparable
            res = evaluate(ppo_policy(model, config), config, opts["eval_split"], opts["eval_episodes"])
            rows.append({"variant": vname, "seed": seed, "timesteps": timesteps, **res})
            logger.info("%s seed %d: reward(full def.)=%.2f TIR=%.3f any-violation=%.4f monitor=%.2f",
                        vname, seed, res["mean_episode_reward"], res["time_in_range"], res["any_violation_rate"],
                        res["pct_Monitoring adjustment"])
    df = pd.DataFrame(rows)
    out = _summarize(df.drop(columns=["timesteps"]), "variant")
    out.insert(1, "timesteps_per_seed", timesteps)
    out.to_csv(resolve_path(config["output"]["tables_dir"]) / "stage12_rev_ablation_matched_budget.csv", index=False)
    return out


def part_safety_sweep(config, opts, timesteps, retrain):
    """Comment 5: robustness of the safety finding to the penalty weight."""
    rows = []
    for pen in opts["safety_penalties"]:
        cfg = _override(config, {"safety": {"safety_violation_penalty": pen}})
        tag = "main" if pen == config["safety"]["safety_violation_penalty"] else f"safety{abs(pen):g}".replace(".", "p")
        for seed in opts["sweep_seeds"]:
            res = evaluate(ppo_policy(train_or_load(cfg, tag, seed, timesteps, retrain), config), config,
                           opts["eval_split"], opts["eval_episodes"])
            rows.append({"safety_penalty": pen, "seed": seed, **res})
            logger.info("penalty %.1f seed %d: hypo=%.4f severe-hyper=%.4f any=%.4f TIR=%.3f", pen, seed,
                        res["hypoglycemia_rate"], res["severe_hyperglycemia_rate"], res["any_violation_rate"], res["time_in_range"])
    out = _summarize(pd.DataFrame(rows), "safety_penalty")
    out.to_csv(resolve_path(config["output"]["tables_dir"]) / "stage12_rev_safety_weight_sweep.csv", index=False)
    _plot_sweep(out, config)
    return out


def part_sensitivity(config, opts, timesteps, retrain):
    """Comment 4: (a) retrain + evaluate under each assumed effect size;
    (b) robustness: policies trained under the default assumption, evaluated
    in twins with a different (mis-specified) effect size."""
    rows = []
    base_mult = (config.get("twin") or {}).get("effect_multiplier", 1.0)
    for mult in opts["effect_multipliers"]:
        cfg = _override(config, {"twin": {"effect_multiplier": mult}})
        tag = "main" if mult == base_mult else f"effect{mult:g}".replace(".", "p")
        for seed in opts["sweep_seeds"]:
            res = evaluate(ppo_policy(train_or_load(cfg, tag, seed, timesteps, retrain), config), cfg, opts["eval_split"], opts["eval_episodes"])
            rows.append({"analysis": "retrained under this effect size", "effect_multiplier": mult, "policy": "PPO", "seed": seed, **res})
            res_mis = evaluate(ppo_policy(train_or_load(config, "main", seed, timesteps, retrain), config), cfg, opts["eval_split"], opts["eval_episodes"])
            rows.append({"analysis": "trained at default, evaluated here", "effect_multiplier": mult, "policy": "PPO", "seed": seed, **res_mis})
        res_rule = evaluate(rule_based_policy, cfg, opts["eval_split"], opts["eval_episodes"])
        rows.append({"analysis": "guideline rule", "effect_multiplier": mult, "policy": "Guideline rule", "seed": -1, **res_rule})
        logger.info("effect x%.1f: guideline TIR=%.3f", mult, res_rule["time_in_range"])
    df = pd.DataFrame(rows)
    df["group"] = df["analysis"] + " | x" + df["effect_multiplier"].astype(str)
    out = _summarize(df.drop(columns=["analysis", "effect_multiplier", "policy"]), "group")
    out.to_csv(resolve_path(config["output"]["tables_dir"]) / "stage12_rev_effect_sensitivity.csv", index=False)
    return out


# =============================================================================
# Helpers
# =============================================================================

def _override(config: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    for section, vals in override.items():
        cfg.setdefault(section, {})
        cfg[section].update(vals)
    return cfg


def _plot_main(summary: pd.DataFrame, config: dict[str, Any]) -> None:
    figs = resolve_path(config["output"]["figures_dir"])
    figs.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (m, title) in zip(axes, [("time_in_range", "Time in range (140-180 mg/dL)"),
                                     ("hypoglycemia_rate", "Hypoglycaemia rate (<70 mg/dL)"),
                                     ("mean_episode_reward", "Mean episode reward")]):
        err = summary[f"{m}_sd"].fillna(0)
        ax.bar(summary["policy"], summary[m], yerr=err, capsize=4, color="#4C72B0")
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Simulation-based policy comparison (held-out test patients; PPO error bars = SD across seeds)")
    fig.tight_layout()
    fig.savefig(figs / "stage10_rev_policy_comparison.png", dpi=150)
    plt.close(fig)


def _plot_sweep(out: pd.DataFrame, config: dict[str, Any]) -> None:
    figs = resolve_path(config["output"]["figures_dir"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, lab in [("hypoglycemia_rate", "Hypoglycaemia"), ("severe_hyperglycemia_rate", "Severe hyperglycaemia"),
                   ("any_violation_rate", "Any violation")]:
        ax.errorbar(-out["safety_penalty"], out[m], yerr=out[f"{m}_sd"], marker="o", capsize=3, label=lab)
    ax.set_xlabel("Safety penalty magnitude |penalty|")
    ax.set_ylabel("Rate per simulated day")
    ax.legend()
    ax.set_title("Safety-penalty weight sweep (simulation)")
    fig.tight_layout()
    fig.savefig(figs / "stage12_rev_safety_weight_sweep.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="main", choices=["tune", "main", "ablation", "safety_sweep", "sensitivity", "all"])
    ap.add_argument("--timesteps", type=int, default=None, help="override ppo.total_timesteps (all parts use the same budget)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test: 2 seeds, 20 episodes")
    ap.add_argument("--retrain", action="store_true", help="ignore saved models and retrain")
    args = ap.parse_args()

    config = load_config()
    opts = {**DEFAULTS, **(config.get("rl_experiments") or {})}
    timesteps = args.timesteps or config["ppo"]["total_timesteps"]
    if args.quick:
        opts.update(main_seeds=[0, 1], ablation_seeds=[0, 1], sweep_seeds=[0], eval_episodes=20,
                    safety_penalties=[0.0, config["safety"]["safety_violation_penalty"]], effect_multipliers=[0.5, 1.0],
                    tune_grid=[{"total_timesteps": 4096, "ent_coef": 0.0}, {"total_timesteps": 8192, "ent_coef": 0.01}])
    parts = ["main", "ablation", "safety_sweep", "sensitivity"] if args.part == "all" else [args.part]
    for p in parts:
        logger.info("===== %s (timesteps per run: %d) =====", p, timesteps)
        {"tune": part_tune, "main": part_main, "ablation": part_ablation, "safety_sweep": part_safety_sweep,
         "sensitivity": part_sensitivity}[p](config, opts, timesteps, args.retrain)
    logger.info("Done. Reminder: all results are SIMULATION-BASED policy evaluation in the digital twin.")


if __name__ == "__main__":
    main()
