"""Step 6 check: prints AGGREGATE counts only (safe to share) for the
revised 30-day readmission label, per patient-level split."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.utils import load_config, resolve_path
from src.pso_feature_selection import compute_readmission_label

cfg = load_config()
d = resolve_path(cfg["data"]["processed_dir"])
traj = pd.read_csv(d / "patient_trajectory_file.csv")
spine = pd.read_csv(d / "patient_admission_spine.csv")
lab = compute_readmission_label(traj, spine, cfg.get("label"))
t = traj[["subject_id", "hadm_id", "split"]].drop_duplicates()
t["y"] = t["hadm_id"].map(lab)
summary = t.groupby("split").agg(
    patients=("subject_id", "nunique"), admissions=("hadm_id", "count"),
    undefined=("y", lambda v: int(v.isna().sum())), positives=("y", lambda v: int((v == 1).sum())),
    negatives=("y", lambda v: int((v == 0).sum())),
)
summary["readmission_rate_%"] = (100 * summary["positives"] / (summary["positives"] + summary["negatives"])).round(1)
pos = t[t["y"] == 1].groupby("split")["subject_id"].nunique()
summary["patients_with_a_positive"] = pos
print(summary.to_string())
out = resolve_path(cfg["output"]["tables_dir"]) / "stage6_label_summary.csv"
summary.to_csv(out)
print(f"Saved to {out}")
