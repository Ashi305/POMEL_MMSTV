"""Stage 3 — Psychometric Reliability & SPACE Ablation Benchmark on Real Survey Cohort.

1. Loads Cronbach's alpha reliability checks from `data/processed/survey_report.json`
   (or computes scale checks if given live records).
2. Runs 5-fold GroupKFold (grouped by anonymous `team_01`..`team_36` IDs) on the real
   154-row `survey_features.parquet` (+ any live validated CSV rows), comparing:
     - Technical-Only (SPACE Activity/Telemetry Proxy)
     - Human-Only (Survey Constructs)
     - Fused MMSTV (Technical Priors + Human Verification)
   under identical XGBoost hyperparameters.
3. Saves ROC-AUC, PR-AUC, R2, and RMSE comparisons to artifacts/ablation_benchmark.json.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from backend import config as C

stage2 = importlib.import_module("backend.2_fuse_and_train_cohort")


def _evaluate_feature_set(
    df: pd.DataFrame,
    features: list[str],
    groups: np.ndarray,
    n_splits: int = 5,
) -> dict[str, Any]:
    X = df[features].astype(float)
    y_def = df["y_defect"].astype(int).values
    y_vel = df["y_velocity_ord"].astype(float).values

    k = max(2, min(n_splits, len(set(groups))))
    oof_def = np.full(len(df), np.nan, dtype=float)
    oof_vel = np.full(len(df), np.nan, dtype=float)

    for tr, te in GroupKFold(n_splits=k).split(X, y_def, groups):
        y_tr = y_def[tr]
        pos = max(float(np.sum(y_tr == 1)), 1.0)
        pw = float(np.sum(y_tr == 0)) / pos
        clf, reg = stage2.make_xgb_models(pos_weight=pw)
        if len(np.unique(y_tr)) == 2:
            clf.fit(X.iloc[tr], y_tr)
            oof_def[te] = clf.predict_proba(X.iloc[te])[:, 1]
        else:
            oof_def[te] = float(np.mean(y_tr))
        reg.fit(X.iloc[tr], y_vel[tr])
        oof_vel[te] = reg.predict(X.iloc[te])

    valid_clf = ~np.isnan(oof_def)
    if valid_clf.any() and len(np.unique(y_def[valid_clf])) == 2:
        roc = float(roc_auc_score(y_def[valid_clf], oof_def[valid_clf]))
        pr = float(average_precision_score(y_def[valid_clf], oof_def[valid_clf]))
    else:
        roc, pr = float("nan"), float("nan")

    valid_reg = ~np.isnan(oof_vel)
    rmse = float(np.sqrt(mean_squared_error(y_vel[valid_reg], oof_vel[valid_reg])))
    r2 = float(r2_score(y_vel[valid_reg], oof_vel[valid_reg]))

    return {
        "n_features": int(len(features)),
        "cdrs_roc_auc": None if np.isnan(roc) else round(roc, 4),
        "cdrs_pr_auc": None if np.isnan(pr) else round(pr, 4),
        "pvi_rmse": round(rmse, 4),
        "pvi_r2": round(r2, 4),
        "oof_cdrs": [None if np.isnan(v) else float(v) for v in oof_def],
        "oof_pvi_raw": [None if np.isnan(v) else float(v) for v in oof_vel],
    }


def _load_reliability_rows(survey_report_path: Path) -> list[dict[str, Any]]:
    p = Path(survey_report_path)
    if not p.exists():
        return []
    rep = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for r in rep.get("reliability", []):
        rows.append({
            "scale": r.get("construct"),
            "k": r.get("k"),
            "n": r.get("n"),
            "alpha": r.get("alpha"),
            "reliable_ge_0_70": r.get("alpha_ok"),
            "scale_mean": r.get("mean"),
            "scale_sd": r.get("sd"),
        })
    return rows


def run_evaluation_and_benchmark(
    priors_path: Path = C.PUBLIC_PRIORS_PATH,
    survey_features_path: Path = C.SURVEY_FEATURES_PATH,
    survey_report_path: Path = C.SURVEY_REPORT_PATH,
    validated_csv: Path = C.VALIDATED_COHORT_CSV,
    out_path: Path = C.ABLATION_BENCHMARK_PATH,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run 5-fold GroupKFold SPACE ablation & reliability checks on the real survey cohort."""
    priors = stage2.load_public_priors(priors_path)
    cohort_df, meta = stage2.load_cohort_dataset(survey_features_path, validated_csv)

    fused = stage2.align_survey_to_priors(cohort_df, priors)
    fused = fused.dropna(subset=["y_defect", "y_velocity_ord"]).reset_index(drop=True)
    groups = fused["team_code"].astype(str).values

    feature_sets = {
        "Technical-Only (SPACE Activity/Telemetry Proxy)": stage2.TECH_PRIOR_FEATURES,
        "Human-Only (Survey Constructs)": stage2.HUMAN_CONSTRUCT_FEATURES,
        "Fused MMSTV (Technical Priors + Human Verification)": stage2.FUSED_FEATURES,
    }

    ablation: dict[str, Any] = {}
    fused_oof_cdrs: list[float | None] = []
    fused_oof_pvi: list[float | None] = []
    for label, feat_cols in feature_sets.items():
        res = _evaluate_feature_set(fused, feat_cols, groups, n_splits=5)
        ablation[label] = {k: v for k, v in res.items() if not k.startswith("oof_")}
        if label.startswith("Fused MMSTV"):
            fused_oof_cdrs = res["oof_cdrs"]
            fused_oof_pvi = res["oof_pvi_raw"]

    calibration_records = []
    for i in range(len(fused)):
        p_val = fused_oof_cdrs[i]
        if p_val is None:
            continue
        calibration_records.append({
            "pred_cdrs": round(float(p_val), 4),
            "actual_defect_bin": int(fused["y_defect"].iloc[i]),
            "actual_bugs_ord": float(fused["y_bugs_ord"].iloc[i]) if "y_bugs_ord" in fused else float(fused["y_defect"].iloc[i]),
            "actual_rework_ord": float(fused["y_rework_ord"].iloc[i]) if "y_rework_ord" in fused and pd.notna(fused["y_rework_ord"].iloc[i]) else None,
            "pred_pvi_raw": round(float(fused_oof_pvi[i]), 4) if fused_oof_pvi[i] is not None else None,
            "actual_velocity_ord": float(fused["y_velocity_ord"].iloc[i]),
        })

    reliability = _load_reliability_rows(survey_report_path)

    report = {
        "data_source": meta["data_source"],
        "n_survey_base": meta["n_survey_base"],
        "n_live_appended": meta["n_live_appended"],
        "n_rows": int(len(fused)),
        "n_teams": int(fused["team_code"].nunique()),
        "cv_folds": int(max(2, min(5, fused["team_code"].nunique()))),
        "reliability": reliability,
        "ablation": ablation,
        "calibration_records": calibration_records,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if verbose:
        print(f"[Stage 3] Ablation Benchmark ({meta['data_source']}, n={len(fused)}, teams={fused['team_code'].nunique()}):")
        for name, m in ablation.items():
            print(f"  {name:52s} ROC-AUC={m['cdrs_roc_auc']}  PR-AUC={m['cdrs_pr_auc']}  RMSE={m['pvi_rmse']}  R2={m['pvi_r2']}")
        print(f"  Saved benchmark to {out_path}")

    return report


if __name__ == "__main__":
    run_evaluation_and_benchmark()
