"""
Phase 10 (ppo_training.py) for SMART-OPRL.

Trains a PPO agent (Stable-Baselines3) inside the Phase 9 digital-twin
environment, and evaluates it against three baselines: random actions,
a fixed "no treatment change" policy, and the transparent rule-based
policy already defined in digital_twin.py.

===============================================================================
LABEL EVERYTHING PRODUCED HERE AS SIMULATION-BASED POLICY EVALUATION.
===============================================================================
Every metric in this module -- reward, risk reduction, safety-violation
rate -- describes behavior INSIDE THE MIMIC-IV-INFORMED DIGITAL TWIN
(Phase 9), not in real patients. The digital twin's transition dynamics
are a documented, rule-based approximation fit on 24 training patients,
not a validated physiological model. Nothing here licenses a claim that
the trained policy provides safe or effective real-world treatment
recommendations. See digital_twin.py's module docstring for the full
empirical/estimated/assumption/synthetic separation this evaluation
inherits.
===============================================================================

Outputs:
    - outputs/models/ppo_diabetes_twin.zip        (final trained PPO model)
    - outputs/models/ppo_checkpoints/              (periodic checkpoints)
    - outputs/tables/stage10_training_episodes.csv (per-episode reward/length during training)
    - outputs/tables/stage10_policy_comparison.csv (PPO vs random vs no-change vs rule-based)
    - outputs/tables/stage10_action_distribution.csv
    - outputs/figures/stage10_training_reward_curve.png
    - outputs/figures/stage10_policy_comparison.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, resolve_path, set_global_seed
from src.digital_twin import DiabetesDigitalTwinEnv, ACTION_NAMES, rule_based_policy

logger = get_logger(__name__)


def make_env(config: dict[str, Any], split: str, seed: int, monitor_path: Path | None = None) -> Monitor:
    env = DiabetesDigitalTwinEnv(config, split=split, seed=seed)
    return Monitor(env, filename=str(monitor_path) if monitor_path else None)


def train_ppo(config: dict[str, Any], model_filename: str = "ppo_diabetes_twin.zip", monitor_filename: str = "stage10_training_episodes") -> tuple[PPO, Path]:
    ppo_cfg = config["ppo"]
    seed = config["random_seed"]
    set_global_seed(seed)

    models_dir = resolve_path(config["output"]["models_dir"])
    checkpoints_dir = models_dir / "ppo_checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Validating environment with Gymnasium's official checker before training...")
    check_env(DiabetesDigitalTwinEnv(config, split="train", seed=seed), skip_render_check=True)
    logger.info("Environment check passed.")

    monitor_path = tables_dir / monitor_filename
    train_env = make_env(config, split="train", seed=seed, monitor_path=monitor_path)

    model = PPO(
        ppo_cfg["policy"],
        train_env,
        learning_rate=ppo_cfg["learning_rate"],
        n_steps=ppo_cfg["n_steps"],
        batch_size=ppo_cfg["batch_size"],
        n_epochs=ppo_cfg["n_epochs"],
        gamma=ppo_cfg["gamma"],
        gae_lambda=ppo_cfg["gae_lambda"],
        clip_range=ppo_cfg["clip_range"],
        ent_coef=ppo_cfg["ent_coef"],
        vf_coef=ppo_cfg["vf_coef"],
        max_grad_norm=ppo_cfg["max_grad_norm"],
        seed=seed,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(ppo_cfg["n_steps"], ppo_cfg["total_timesteps"] // 10),
        save_path=str(checkpoints_dir),
        name_prefix=Path(model_filename).stem,
    )

    logger.info("Training PPO for %d timesteps (n_steps=%d, batch_size=%d)...",
                ppo_cfg["total_timesteps"], ppo_cfg["n_steps"], ppo_cfg["batch_size"])
    model.learn(total_timesteps=ppo_cfg["total_timesteps"], callback=checkpoint_callback, progress_bar=False)

    final_path = models_dir / model_filename
    model.save(str(final_path))
    logger.info("Saved final trained PPO model to %s", final_path)

    monitor_csv = Path(str(monitor_path) + ".monitor.csv")
    if monitor_csv.exists():
        episodes_df = pd.read_csv(monitor_csv, skiprows=1)
        episodes_df.to_csv(tables_dir / f"{monitor_filename}.csv", index=False)
        save_training_curve(episodes_df, config)
        logger.info("Saved %d training-episode records.", len(episodes_df))

    return model, final_path


def save_training_curve(episodes_df: pd.DataFrame, config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(episodes_df.index, episodes_df["r"], alpha=0.3, color="steelblue", label="Episode reward")
    if len(episodes_df) >= 10:
        rolling = episodes_df["r"].rolling(window=max(5, len(episodes_df) // 20), min_periods=1).mean()
        ax.plot(episodes_df.index, rolling, color="darkblue", linewidth=2, label="Rolling mean")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode reward")
    ax.set_title("PPO Training Reward (simulation-based, digital twin only)")
    ax.legend()
    fig.tight_layout()
    path = figures_dir / "stage10_training_reward_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved training reward curve to %s", path)


# =============================================================================
# Policy evaluation
# =============================================================================

def _ppo_policy(model: PPO):
    def policy_fn(env: DiabetesDigitalTwinEnv, state: np.ndarray) -> int:
        action, _ = model.predict(state, deterministic=True)
        return int(action)
    return policy_fn


def _random_policy(env: DiabetesDigitalTwinEnv, state: np.ndarray) -> int:
    return int(env.action_space.sample())


def _no_change_policy(env: DiabetesDigitalTwinEnv, state: np.ndarray) -> int:
    return 0


def evaluate_policy(
    policy_fn: Callable[[DiabetesDigitalTwinEnv, np.ndarray], int],
    config: dict[str, Any], split: str, n_episodes: int, seeds: list[int],
) -> dict[str, Any]:
    """Runs `policy_fn` for n_episodes per seed, across multiple seeds
    (robustness across random seeds, per project requirement)."""
    per_seed_rewards = []
    all_episode_rows = []
    action_counts = {a: 0 for a in ACTION_NAMES}
    total_steps = 0
    total_violations = 0
    n_terminated_unsafe = 0

    for seed in seeds:
        env = DiabetesDigitalTwinEnv(config, split=split, seed=seed)
        seed_rewards = []
        for ep in range(n_episodes):
            state, info = env.reset(seed=seed * 10_000 + ep)
            risk_start = info["risk"]
            ep_reward = 0.0
            done = False
            while not done:
                action = policy_fn(env, state)
                action_counts[action] += 1
                state, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                total_steps += 1
                if info["safety_violation"]:
                    total_violations += 1
                done = terminated or truncated
            risk_end = info["risk"]
            if terminated:
                n_terminated_unsafe += 1

            seed_rewards.append(ep_reward)
            all_episode_rows.append({
                "seed": seed, "episode": ep, "reward": ep_reward, "episode_length": env.step_count,
                "risk_start": risk_start, "risk_end": risk_end, "risk_reduction": risk_start - risk_end,
                "terminated_unsafe": terminated,
            })
        per_seed_rewards.append(np.mean(seed_rewards))

    episodes_df = pd.DataFrame(all_episode_rows)
    n_total_episodes = len(episodes_df)

    return {
        "mean_reward": episodes_df["reward"].mean(),
        "std_reward": episodes_df["reward"].std(),
        "reward_std_across_seeds": float(np.std(per_seed_rewards)),  # robustness across seeds
        "mean_risk_reduction": episodes_df["risk_reduction"].mean(),
        "mean_episode_length": episodes_df["episode_length"].mean(),
        "safety_violation_rate": total_violations / total_steps if total_steps > 0 else np.nan,
        "pct_episodes_terminated_unsafe": n_terminated_unsafe / n_total_episodes if n_total_episodes > 0 else np.nan,
        "action_distribution": {ACTION_NAMES[a]: c / total_steps if total_steps > 0 else 0 for a, c in action_counts.items()},
        "episodes_df": episodes_df,
    }


def run_policy_comparison(model: PPO, config: dict[str, Any], split: str = "val",
                           n_episodes: int = 20, seeds: list[int] | None = None) -> pd.DataFrame:
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]  # multiple seeds for robustness reporting

    policies = {
        "PPO (trained)": _ppo_policy(model),
        "Random": _random_policy,
        "No treatment change": _no_change_policy,
        "Rule-based": rule_based_policy,
    }

    rows = []
    action_dist_rows = []
    for name, policy_fn in policies.items():
        logger.info("Evaluating policy '%s' on '%s' split (%d episodes x %d seeds)...", name, split, n_episodes, len(seeds))
        result = evaluate_policy(policy_fn, config, split, n_episodes, seeds)
        rows.append({
            "policy": name, "n_episodes": n_episodes * len(seeds), "n_seeds": len(seeds),
            "mean_reward": round(result["mean_reward"], 4),
            "std_reward": round(result["std_reward"], 4),
            "reward_std_across_seeds": round(result["reward_std_across_seeds"], 4),
            "mean_risk_reduction": round(result["mean_risk_reduction"], 4),
            "mean_episode_length": round(result["mean_episode_length"], 2),
            "safety_violation_rate": round(result["safety_violation_rate"], 4),
            "pct_episodes_terminated_unsafe": round(result["pct_episodes_terminated_unsafe"], 4),
        })
        for action_name, freq in result["action_distribution"].items():
            action_dist_rows.append({"policy": name, "action": action_name, "frequency": round(freq, 4)})
        logger.info("'%s': mean_reward=%.3f, safety_violation_rate=%.4f, mean_risk_reduction=%.4f",
                    name, result["mean_reward"], result["safety_violation_rate"], result["mean_risk_reduction"])

    comparison_df = pd.DataFrame(rows)
    action_dist_df = pd.DataFrame(action_dist_rows)

    tables_dir = resolve_path(config["output"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(tables_dir / "stage10_policy_comparison.csv", index=False)
    action_dist_df.to_csv(tables_dir / "stage10_action_distribution.csv", index=False)
    logger.info("Saved policy comparison (SIMULATION-BASED, digital twin only) to stage10_policy_comparison.csv")

    save_comparison_plot(comparison_df, config)
    return comparison_df


def save_comparison_plot(comparison_df: pd.DataFrame, config: dict[str, Any]) -> None:
    figures_dir = resolve_path(config["output"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].bar(comparison_df["policy"], comparison_df["mean_reward"],
                yerr=comparison_df["reward_std_across_seeds"], capsize=4, color="steelblue")
    axes[0].set_title("Mean episode reward\n(error bars: std across seeds)")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].bar(comparison_df["policy"], comparison_df["safety_violation_rate"], color="firebrick")
    axes[1].set_title("Safety-violation rate\n(per simulated step)")
    axes[1].tick_params(axis="x", rotation=30)

    axes[2].bar(comparison_df["policy"], comparison_df["mean_risk_reduction"], color="seagreen")
    axes[2].set_title("Mean predicted-risk reduction\n(digital twin only)")
    axes[2].tick_params(axis="x", rotation=30)

    fig.suptitle("SIMULATION-BASED policy comparison -- digital twin, not clinical validation")
    fig.tight_layout()
    path = figures_dir / "stage10_policy_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved policy comparison plot to %s", path)


def main() -> None:
    config = load_config()
    model, model_path = train_ppo(config)
    run_policy_comparison(model, config, split="val", n_episodes=20, seeds=[0, 1, 2, 3, 4])
    logger.info("=== Reminder: all results above are SIMULATION-BASED POLICY EVALUATION in the MIMIC-IV-informed digital twin, not clinical validation. ===")


if __name__ == "__main__":
    main()