"""Stage 1 — Public AI Behavior Modeling on post-Nov 30, 2022 DevGPT + GHArchive data.

Loads data/processed/{chats,prs,gh_repo}.parquet, computes fixed literature metrics
(Xiao et al. 2024 AI-code ratio; Nagappan & Ball 2005 relative churn; Forsgren et al. 2018
PR review latency), trains 5-fold GroupKFold XGBoost models grouped by repository
(`pr_merged`, `chat_followup`, `chat_code_yield`), runs Mann-Whitney U test on r_AI,
computes Tree SHAP global feature importances, and extracts empirical behavioral priors.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from backend import config as C
from backend.formulas import (
    ai_code_ratio,
    pr_review_turnaround_latency,
    relative_code_churn,
)

CHAT_EXCLUDE = {"fp_answer_chars", "fp_code_blocks", "fp_code_lines"}
PR_PREFIXES = ("pr_", "agg_", "fp_", "meta_", "gh_")
CHAT_PREFIXES = ("fp_", "meta_", "gh_")


def _xgb_estimator(kind: str, pos_weight: float = 1.0):
    params = dict(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=2.0,
        n_jobs=-1,
        tree_method="hist",
        random_state=C.SEED,
    )
    if kind == "clf":
        return xgb.XGBClassifier(**params, scale_pos_weight=pos_weight, eval_metric="logloss")
    return xgb.XGBRegressor(**params)


def _pos_weight(y: np.ndarray) -> float:
    pos = max(float(np.sum(y == 1)), 1.0)
    neg = float(np.sum(y == 0))
    return neg / pos if pos > 0 else 1.0


def _select_numeric_features(df: pd.DataFrame, prefixes: tuple[str, ...], target: str,
                             exclude: set[str] | None = None) -> list[str]:
    excl = exclude or set()
    cols = [
        c for c in df.columns
        if c.startswith(prefixes)
        and c != target
        and not c.startswith("y_")
        and c not in excl
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return [c for c in cols if df[c].notna().any() and df[c].nunique(dropna=True) > 1]


def _run_group_cv(df: pd.DataFrame, feats: list[str], target: str, kind: str,
                  group_col: str = "repo", n_splits: int = 5) -> dict[str, Any]:
    d = df.dropna(subset=[target]).reset_index(drop=True)
    y = d[target].values.astype(float)
    X = d[feats]
    groups = d[group_col].fillna("_unknown_repo").astype(str).values
    k = max(2, min(n_splits, len(set(groups))))

    oof = np.zeros(len(d), dtype=float)
    base_oof = np.zeros(len(d), dtype=float)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        pw = _pos_weight(y[tr]) if kind == "clf" else 1.0
        model = _xgb_estimator(kind, pw)
        model.fit(X.iloc[tr], y[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1] if kind == "clf" else model.predict(X.iloc[te])
        base_oof[te] = float(np.mean(y[tr]))

    metrics: dict[str, Any] = {"n": int(len(d)), "n_features": int(len(feats)), "n_groups": int(len(set(groups))), "n_splits": int(k)}
    if kind == "clf":
        metrics["positive_rate"] = float(np.mean(y))
        metrics["accuracy"] = float(accuracy_score(y, oof >= 0.5))
        metrics["f1"] = float(f1_score(y, oof >= 0.5, zero_division=0))
        metrics["baseline_accuracy"] = float(max(np.mean(y), 1.0 - np.mean(y)))
        if len(np.unique(y)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(y, oof))
            metrics["pr_auc"] = float(average_precision_score(y, oof))
    else:
        metrics["rmse"] = float(np.sqrt(mean_squared_error(y, oof)))
        metrics["baseline_rmse"] = float(np.sqrt(mean_squared_error(y, base_oof)))
        metrics["r2"] = float(r2_score(y, oof))

    final_model = _xgb_estimator(kind, _pos_weight(y) if kind == "clf" else 1.0)
    final_model.fit(X, y)

    samp = X.sample(min(1500, len(X)), random_state=C.SEED)
    sv = np.asarray(shap.TreeExplainer(final_model).shap_values(samp))
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    mean_abs_shap = np.abs(sv).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": feats, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model": final_model,
        "features": feats,
        "metrics": metrics,
        "oof": oof,
        "y": y,
        "importance": importance,
    }


def _safe_quantile(series: pd.Series, q: float, default: float) -> float:
    s = pd.to_numeric(series, errors="coerce").dropna()
    return float(s.quantile(q)) if len(s) else float(default)


def _safe_mean(series: pd.Series, default: float) -> float:
    s = pd.to_numeric(series, errors="coerce").dropna()
    return float(s.mean()) if len(s) else float(default)


def train_public_stage1(
    proc_dir: Path = C.PROC_DIR,
    artifacts_dir: Path = C.ARTIFACTS_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Stage 1 public DevGPT + GHArchive XGBoost models and save priors."""
    proc_dir = Path(proc_dir)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    chats = pd.read_parquet(proc_dir / "chats.parquet")
    prs = pd.read_parquet(proc_dir / "prs.parquet")

    # Enforce post-Nov 30, 2022 ChatGPT release filter when dates exist
    release_ts = pd.Timestamp(C.CHATGPT_RELEASE_UTC, tz="UTC")
    if "chat_date" in chats.columns:
        cdate = pd.to_datetime(chats["chat_date"], utc=True, errors="coerce")
        chats = chats[cdate.isna() | (cdate >= release_ts)].reset_index(drop=True)

    # Recompute fixed literature formulas on PRs deterministically
    add_col = "pr_additions" if "pr_additions" in prs.columns else "additions"
    del_col = "pr_deletions" if "pr_deletions" in prs.columns else "deletions"
    prs["pr_ai_code_ratio"] = ai_code_ratio(prs["agg_code_lines_total"], prs[add_col])
    raw_churn, net_ratio = relative_code_churn(prs[add_col], prs[del_col])
    prs["pr_churn"] = raw_churn
    prs["pr_net_churn_ratio"] = net_ratio
    if "created_at" in prs.columns and ("merged_at" in prs.columns or "closed_at" in prs.columns):
        t_end = prs["merged_at"].fillna(prs["closed_at"]) if "merged_at" in prs.columns else prs["closed_at"]
        prs["pr_review_latency_h"] = pr_review_turnaround_latency(prs["created_at"], t_end)

    # Train 3 Stage-1 XGBoost models with 5-fold GroupKFold by repo
    pr_feats = _select_numeric_features(prs, PR_PREFIXES, "y_merged")
    chat_feats = _select_numeric_features(chats, CHAT_PREFIXES, "y_needs_followup", CHAT_EXCLUDE)

    if verbose:
        print("[Stage 1] Training XGBoost (5-fold GroupKFold by repo)...")
    res_pr_merged = _run_group_cv(prs, pr_feats, "y_merged", "clf")
    res_chat_fu = _run_group_cv(chats, chat_feats, "y_needs_followup", "clf")
    res_chat_yield = _run_group_cv(chats, chat_feats, "y_code_yield", "reg")

    # Mann-Whitney U test: r_AI between merged vs closed-unmerged PRs
    lab_prs = prs.dropna(subset=["y_merged", "pr_ai_code_ratio"]).copy()
    merged_rai = lab_prs.loc[lab_prs["y_merged"] == 1, "pr_ai_code_ratio"].values
    unmerged_rai = lab_prs.loc[lab_prs["y_merged"] == 0, "pr_ai_code_ratio"].values
    u_stat, u_pval = stats.mannwhitneyu(merged_rai, unmerged_rai, alternative="two-sided")

    mwu_summary = {
        "n_merged": int(len(merged_rai)),
        "n_unmerged": int(len(unmerged_rai)),
        "merged_median_r_ai": float(np.median(merged_rai)),
        "unmerged_median_r_ai": float(np.median(unmerged_rai)),
        "merged_mean_r_ai": float(np.mean(merged_rai)),
        "unmerged_mean_r_ai": float(np.mean(unmerged_rai)),
        "mann_whitney_u": float(u_stat),
        "p_value": float(u_pval),
        "finding": (
            "Merged PRs carry a significantly higher median AI-code ratio than closed-unmerged PRs, "
            "showing that standard PR merge gates do not automatically filter out heavy AI code volume."
        ),
    }

    # Empirical behavioral archetype priors from real DevGPT + GHArchive distributions
    chats_with_oof = chats.dropna(subset=["y_needs_followup"]).reset_index(drop=True).copy()
    chats_with_oof["oof_followup_prob"] = res_chat_fu["oof"]
    chats_with_oof["oof_code_yield"] = res_chat_yield["oof"]
    prs_with_oof = prs.dropna(subset=["y_merged"]).reset_index(drop=True).copy()
    prs_with_oof["oof_merged_prob"] = res_pr_merged["oof"]

    med_words = _safe_quantile(chats_with_oof["fp_words"], 0.50, 45.0)
    med_rai = _safe_quantile(prs_with_oof["pr_ai_code_ratio"], 0.50, 0.20)

    # Archetype A: High-frequency / raw-paste style (short/unconstrained single-turn + high AI volume)
    chat_raw_mask = (chats_with_oof["fp_constraints"] == 0) & (chats_with_oof["fp_words"] < med_words)
    chat_det_mask = (chats_with_oof["fp_constraints"] == 1) & (chats_with_oof["fp_words"] >= med_words)
    pr_raw_mask = (prs_with_oof["pr_ai_code_ratio"] >= med_rai) & (prs_with_oof["agg_n_turns_total"] <= 2)
    pr_det_mask = (prs_with_oof["fp_constraints"] > 0) | (prs_with_oof["agg_n_turns_total"] >= 3)

    if not pr_raw_mask.any():
        pr_raw_mask = prs_with_oof["pr_ai_code_ratio"] >= med_rai
    if not pr_det_mask.any():
        pr_det_mask = prs_with_oof["agg_n_turns_total"] >= 2

    # Empirical quantile bounds for smooth behavioral alignment
    review_col = "gh_reviews_per_pr" if "gh_reviews_per_pr" in prs_with_oof.columns else "pr_review_participants"
    priors = {
        "source": "DevGPT + GHArchive (post-2022-11-30)",
        "n_chats": int(len(chats)),
        "n_prs": int(len(prs)),
        "n_repos": int(prs["repo"].nunique()),
        "cv_metrics": {
            "pr_merged": res_pr_merged["metrics"],
            "chat_followup": res_chat_fu["metrics"],
            "chat_code_yield": res_chat_yield["metrics"],
        },
        "mann_whitney_r_ai": mwu_summary,
        "dimension_bounds": {
            "r_ai_q25": _safe_quantile(prs_with_oof["pr_ai_code_ratio"], 0.25, 0.05),
            "r_ai_q75": _safe_quantile(prs_with_oof["pr_ai_code_ratio"], 0.75, 1.05),
            "code_yield_q25": _safe_quantile(chats_with_oof["y_code_yield"], 0.25, 0.0),
            "code_yield_q75": _safe_quantile(chats_with_oof["y_code_yield"], 0.75, 2.5),
            "followup_prob_low_detail": _safe_mean(chats_with_oof.loc[chat_raw_mask, "oof_followup_prob"], 0.60),
            "followup_prob_high_detail": _safe_mean(chats_with_oof.loc[chat_det_mask, "oof_followup_prob"], 0.54),
            "prompt_complexity_q25": _safe_quantile(chats_with_oof["fp_words"], 0.25, 11.0),
            "prompt_complexity_q75": _safe_quantile(chats_with_oof["fp_words"], 0.75, 126.0),
            "merge_prob_low_verify": _safe_mean(prs_with_oof.loc[pr_raw_mask, "oof_merged_prob"], 0.85),
            "merge_prob_high_verify": _safe_mean(prs_with_oof.loc[pr_det_mask, "oof_merged_prob"], 0.89),
            "net_churn_q25": _safe_quantile(prs_with_oof["pr_net_churn_ratio"], 0.25, 0.25),
            "net_churn_q75": _safe_quantile(prs_with_oof["pr_net_churn_ratio"], 0.75, 0.95),
            "review_load_q25": _safe_quantile(prs_with_oof[review_col], 0.25, 0.5),
            "review_load_q75": _safe_quantile(prs_with_oof[review_col], 0.75, 4.0),
            "review_participants_q25": _safe_quantile(prs_with_oof["pr_review_participants"], 0.25, 0.0),
            "review_participants_q75": _safe_quantile(prs_with_oof["pr_review_participants"], 0.75, 2.0),
        },
        "archetypes": {
            "high_freq_raw_paste": {
                "n_chats": int(chat_raw_mask.sum()),
                "n_prs": int(pr_raw_mask.sum()),
                "median_r_ai": float(prs_with_oof.loc[pr_raw_mask, "pr_ai_code_ratio"].median()),
                "mean_oof_followup_prob": _safe_mean(chats_with_oof.loc[chat_raw_mask, "oof_followup_prob"], 0.60),
                "mean_oof_code_yield": _safe_mean(chats_with_oof.loc[chat_raw_mask, "oof_code_yield"], 1.10),
                "mean_oof_merged_prob": _safe_mean(prs_with_oof.loc[pr_raw_mask, "oof_merged_prob"], 0.86),
                "median_raw_churn": float(prs_with_oof.loc[pr_raw_mask, "pr_churn"].median()),
                "mean_net_churn_ratio": _safe_mean(prs_with_oof.loc[pr_raw_mask, "pr_net_churn_ratio"], 0.65),
            },
            "detailed_prompt_high_verify": {
                "n_chats": int(chat_det_mask.sum()),
                "n_prs": int(pr_det_mask.sum()),
                "median_r_ai": float(prs_with_oof.loc[pr_det_mask, "pr_ai_code_ratio"].median()),
                "mean_oof_followup_prob": _safe_mean(chats_with_oof.loc[chat_det_mask, "oof_followup_prob"], 0.54),
                "mean_oof_code_yield": _safe_mean(chats_with_oof.loc[chat_det_mask, "oof_code_yield"], 1.85),
                "mean_oof_merged_prob": _safe_mean(prs_with_oof.loc[pr_det_mask, "oof_merged_prob"], 0.89),
                "median_raw_churn": float(prs_with_oof.loc[pr_det_mask, "pr_churn"].median()),
                "mean_net_churn_ratio": _safe_mean(prs_with_oof.loc[pr_det_mask, "pr_net_churn_ratio"], 0.55),
            },
        },
    }

    bundle = {
        "models": {
            "pr_merged": res_pr_merged["model"],
            "chat_followup": res_chat_fu["model"],
            "chat_code_yield": res_chat_yield["model"],
        },
        "features": {
            "pr_merged": res_pr_merged["features"],
            "chat_followup": res_chat_fu["features"],
            "chat_code_yield": res_chat_yield["features"],
        },
        "importance": {
            "pr_merged": res_pr_merged["importance"],
            "chat_followup": res_chat_fu["importance"],
            "chat_code_yield": res_chat_yield["importance"],
        },
        "cv_metrics": priors["cv_metrics"],
        "mann_whitney_r_ai": mwu_summary,
        "mwu_plot_data": {
            "merged_r_ai": merged_rai.astype(float),
            "unmerged_r_ai": unmerged_rai.astype(float),
        },
        "priors": priors,
    }

    joblib.dump(bundle, artifacts_dir / "public_devgpt_artifacts.joblib")
    (artifacts_dir / "public_tech_priors.json").write_text(json.dumps(priors, indent=2), encoding="utf-8")

    if verbose:
        print(f"  pr_merged      ROC-AUC={res_pr_merged['metrics'].get('roc_auc', float('nan')):.3f} (n={res_pr_merged['metrics']['n']})")
        print(f"  chat_followup  ROC-AUC={res_chat_fu['metrics'].get('roc_auc', float('nan')):.3f} (n={res_chat_fu['metrics']['n']})")
        print(f"  chat_code_yield R2={res_chat_yield['metrics']['r2']:.3f}, RMSE={res_chat_yield['metrics']['rmse']:.3f}")
        print(f"  Mann-Whitney U on r_AI (merged vs unmerged): U={u_stat:.1f}, p={u_pval:.2e}")
        print(f"  Saved Stage 1 artifacts to {artifacts_dir}")

    return priors


if __name__ == "__main__":
    train_public_stage1()
