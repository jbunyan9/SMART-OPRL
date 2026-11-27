# SMART-OPRL

**S**afe, **M**odular, **A**uditable **R**einforcement-learning **T**oolkit for
**O**ptimization-based **P**ersonalized **R**einforcement **L**earning in
Type 2 Diabetes Management.

Two-part design:
1. **MIMIC-IV** → real clinical observations (cohort, features, risk model).
2. **Digital-twin simulator** (Gymnasium-compatible) → sequential PPO training.

MIMIC-IV informs the simulator; PPO is trained and evaluated **only in
simulation**. Nothing in this repository should be described as a
clinically validated treatment recommendation.

## Project structure

```text
smart_oprl/
├── data/
│   ├── raw/            # Untouched MIMIC-IV extract (gitignored)
│   ├── interim/         # Cleaned per-table outputs (Phase 2)
│   └── processed/       # Merged / feature-engineered / state datasets
├── configs/
│   └── config.yaml       # All paths, seeds, hyperparameters, thresholds
├── src/
│   ├── utils.py                    # config loading, logging, seeding
│   ├── data_preprocessing.py       # Phase 1-2: schema inspection + cleaning
│   ├── merge_tables.py             # Phase 3: validated table joins
│   ├── diabetes_filter.py          # Phase 4: T2DM cohort selection
│   ├── feature_engineering.py      # Phase 5: interpretable features
│   ├── patient_state_generation.py # Phase 6: time-indexed states s_t
│   ├── pso_feature_selection.py    # Phase 7: binary PSO feature selection
│   ├── patient_risk_model.py       # Phase 8: supervised risk models
│   ├── digital_twin.py             # Phase 9: Gymnasium environment
│   ├── ppo_training.py             # Phase 10: PPO via Stable-Baselines3
│   ├── shap_explainability.py      # Phase 11: SHAP for model + policy
│   └── performance_evaluation.py   # Phase 12-13: evaluation + ablations
├── scripts/
│   └── run_pipeline.py   # Single-command orchestrator
├── tests/                 # Unit tests (one file per src/ module, eventually)
├── outputs/
│   ├── models/    # Saved model artifacts (.pkl, .zip for SB3, etc.)
│   ├── figures/   # PNG/PDF plots
│   ├── tables/    # CSV / LaTeX result tables + stage reports
│   └── logs/      # Per-module run logs
├── .vscode/        # Editor config (launch.json, settings.json, tasks.json)
├── requirements.txt
└── README.md
```

## Build order (staged delivery)

Each stage is implemented, tested, and reviewed before the next begins.

| Stage | Modules | Status |
|---|---|---|
| 1 | `data_preprocessing.py` (`inspect_schema`) | ✅ Done |
| 2 | `data_preprocessing.py` (cleaning), `merge_tables.py` | ⏳ Next |
| 3 | `diabetes_filter.py`, `feature_engineering.py` | Not started |
| 4 | `patient_state_generation.py`, `pso_feature_selection.py` | Not started |
| 5 | `patient_risk_model.py` | Not started |
| 6 | `digital_twin.py` | Not started |
| 7 | `ppo_training.py` | Not started |
| 8 | `shap_explainability.py`, `performance_evaluation.py` | Not started |
| 9 | Documentation / reproducibility artifacts | Not started |

## Dataset note

`configs/config.yaml` currently points at the **MIMIC-IV Clinical Database
Demo v2.2** (open access, 100 patients) under `data.dataset_variant:
"demo-2.2"`. This is enough to build and validate the pipeline end-to-end,
but is **not** statistically representative. Before reporting any real
results, swap in the full credentialed MIMIC-IV v3.1 release by updating
`data.mimic_root` and `data.dataset_variant` in the config — no code changes
should be required elsewhere.

## Setup

```powershell
# From the project root (this folder)
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

In VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the
`.venv` interpreter created above.

## Running

Always run modules as packages (`-m`), from the project root, so the
`src.*` imports resolve correctly:

```powershell
python -m src.data_preprocessing
python -m src.merge_tables            # once implemented
python -m src.diabetes_filter         # once implemented
# ... etc, one command per src/ module

# Or the whole pipeline at once:
python scripts/run_pipeline.py --config configs/config.yaml
```

In VS Code, use the **Run and Debug** panel (F5) and pick a configuration
from `launch.json`, or `Ctrl+Shift+B` to run the default build task — both
are pre-configured to run modules correctly instead of as bare scripts.

## Rules this codebase follows

- Never fabricate missing MIMIC-IV fields or silently skip a missing table —
  stop and report it.
- Patient-level train/val/test splits only; never split by row/event.
- Fit imputers/scalers/encoders/feature-selectors on the training set only.
- PPO is trained and evaluated **in simulation only**; results are reported
  as simulation-based policy evaluation, not clinical validation.
- SHAP explains model-output associations, not causality.
