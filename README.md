# SMART-OPRL

**Leakage-safe, optimization-driven reinforcement learning for glycaemia-centred treatment decisions in type 2 diabetes**

SMART-OPRL learns treatment-adjustment policies for patients with type 2 diabetes from electronic health records. It combines leakage-safe feature engineering, particle swarm optimization (PSO) for state selection, a glycaemia-centred digital twin, proximal policy optimization (PPO) and explainability analysis.

## Pipeline

1. **Cohort and features:** T2DM cohort from MIMIC-IV v3.1; features use only information recorded before each admission.
2. **Patient-level split:** 70/15/15 by patient; preprocessing fitted on training patients only.
3. **PSO feature selection:** fitness computed on training data only; compared with L1, mutual information, RFE and random subsets.
4. **Risk models:** 30-day readmission prediction with patient-grouped cross-validation.
5. **Digital twin:** Gymnasium environment initialised from real patients, with a glycaemic reward (ADA 140–180 mg/dL target) and safety penalties.
6. **PPO policy:** 10 seeds, compared with four baselines, including a guideline rule.
7. **Robustness:** reward ablations, safety-penalty sweep and treatment-effect sensitivity.
8. **Explainability:** SHAP for the risk model, feature selection and policy; no demographic inputs to the policy.

## Data access

This repository contains code only. MIMIC-IV v3.1 must be obtained from PhysioNet (https://doi.org/10.13026/kpb9-mt58) under its data use agreement.

## Usage

Python 3.11: `pip install -r requirements.txt`, then set your MIMIC-IV path in `configs/config.yaml`.

## Note

Results are simulation-based. For research only; not for clinical use.

## Citation

Kurakula JB, Dara S. SMART-OPRL: a leakage-safe, optimization-driven reinforcement learning framework for glycaemia-centred treatment decisions in type 2 diabetes (under review).
