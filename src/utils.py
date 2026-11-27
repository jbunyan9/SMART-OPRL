"""
Shared utility functions for the SMART-OPRL pipeline.

Includes configuration loading, logging setup, reproducibility helpers,
and small I/O conveniences used across pipeline stages.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load the project YAML configuration.

    Parameters
    ----------
    config_path:
        Path to the config file. Relative paths are resolved against the
        project root (the parent of ``src/``).

    Returns
    -------
    dict
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def set_global_seed(seed: int) -> None:
    """Set random seeds for Python's ``random`` and NumPy for reproducibility.

    Seeding for PyTorch / Gymnasium / Stable-Baselines3 is handled separately
    in the modules that use them (ppo_training.py), since those libraries
    are not required for every pipeline stage.
    """
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str, log_dir: str | Path = "outputs/logs", level: int = logging.INFO) -> logging.Logger:
    """Create (or retrieve) a logger that writes to both console and a file.

    Parameters
    ----------
    name:
        Logger name, typically the module name (e.g. ``__name__``).
    log_dir:
        Directory (relative to project root, unless absolute) where the
        log file will be written.
    level:
        Logging level.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Logger already configured; avoid duplicate handlers on re-import.
        return logger

    logger.setLevel(level)

    log_path = resolve_path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path / f"{name.replace('.', '_')}.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def require_table(table_path: Path, table_name: str) -> None:
    """Raise a clear, actionable error if a required table is missing.

    This enforces the project rule: never silently fabricate missing
    MIMIC-IV fields or tables. If something required is absent, stop and
    report it.
    """
    if not table_path.exists():
        raise FileNotFoundError(
            f"Required MIMIC-IV table '{table_name}' was not found at "
            f"'{table_path}'. Stopping rather than proceeding with "
            f"incomplete or fabricated data. Verify the dataset path in "
            f"configs/config.yaml."
        )
