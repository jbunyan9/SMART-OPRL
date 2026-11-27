"""
run_pipeline.py — single-command entry point for the full SMART-OPRL pipeline.

STATUS: Stage 1 (schema inspection) is wired up. Later stages are added as
they are implemented — see README.md for the build order. Each stage is
run behind a try/except that stops the pipeline with a clear message rather
than silently continuing on failure or missing data, per project rules.

Usage:
    python scripts/run_pipeline.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when run directly (python scripts/run_pipeline.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_logger, load_config, set_global_seed  # noqa: E402
from src.data_preprocessing import inspect_schema, save_inspection_report  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SMART-OPRL pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--stop-after",
        type=str,
        default="schema_inspection",
        choices=["schema_inspection"],  # extend as later stages are implemented
        help="Stage to stop after (more choices added as stages are built).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_global_seed(config["random_seed"])

    logger.info("=== SMART-OPRL pipeline starting ===")
    logger.info("Config: %s", args.config)
    logger.info("Dataset variant: %s", config["data"].get("dataset_variant", "unknown"))

    # ---- Stage 1: schema inspection -----------------------------------
    logger.info("--- Stage 1: schema inspection ---")
    reports = inspect_schema(config)
    save_inspection_report(reports, config)

    n_missing = sum(1 for r in reports.values() if not r.found)
    if n_missing > 0:
        logger.error(
            "%d required table(s) missing. Stopping pipeline rather than "
            "proceeding with incomplete data.", n_missing,
        )
        sys.exit(1)

    if args.stop_after == "schema_inspection":
        logger.info("Stopping after schema_inspection as requested.")
        return

    # ---- Later stages are appended here as they are implemented -------
    # Stage 2: preprocessing + merge_tables
    # Stage 3: diabetes_filter + feature_engineering
    # Stage 4: patient_state_generation + pso_feature_selection
    # Stage 5: patient_risk_model
    # Stage 6: digital_twin
    # Stage 7: ppo_training
    # Stage 8: shap_explainability + performance_evaluation
    # Stage 9: documentation / reproducibility artifacts


if __name__ == "__main__":
    main()
