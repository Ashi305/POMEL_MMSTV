"""Task definitions, feature selection, metrics and group-aware splitting shared by XGBoost and the GNN."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

from mmstv import config as C

CHAT_PREFIXES = ("fp_", "meta_", "gh_")
PR_PREFIXES = ("agg_", "fp_", "meta_", "gh_")
COHORT_PREFIXES = ("coh_",)          # cohort GitHub telemetry; hum_* is added through EXTRA_FEATURE_PREFIXES

TASKS = {
    "chat_followup": dict(
        title="Does the first prompt need a follow-up?", table="chats", target="y_needs_followup", kind="clf",
        prefixes=CHAT_PREFIXES, exclude=["fp_answer_chars", "fp_code_blocks", "fp_code_lines"],
        desc="Predicts whether a conversation continues past turn 1, using only the first prompt's style, "
             "topic, repo language and (if available) repo GitHub activity. A rough proxy for 'the first answer was not enough'."),
    "chat_code_yield": dict(
        title="How much code does the first prompt produce?", table="chats", target="y_code_yield", kind="reg",
        prefixes=CHAT_PREFIXES, exclude=["fp_answer_chars", "fp_code_blocks", "fp_code_lines"],
        desc="Predicts log(1 + lines of code in ChatGPT's first answer) from how the prompt was written."),
    "pr_merged": dict(
        title="Is a PR that cites ChatGPT merged?", table="prs", target="y_merged", kind="clf",
        prefixes=("pr_",) + PR_PREFIXES, exclude=[],
        desc="Among closed PRs that link ChatGPT chats: merged vs closed unmerged, from PR size, "
             "prompt features of the linked chats, AI-code ratio, and repo activity."),
    "pr_churn": dict(
        title="PR size from prompt behaviour", table="prs", target="y_churn", kind="reg",
        prefixes=PR_PREFIXES, exclude=[],
        desc="Predicts log(1 + additions + deletions) of the PR purely from the prompts used and repo context."),
    "pr_ttc": dict(
        title="PR time-to-close", table="prs", target="y_ttc", kind="reg",
        prefixes=("pr_",) + PR_PREFIXES, exclude=[],
        desc="Predicts log(1 + hours from PR creation to merge/close). Skipped automatically while the DevGPT "
             "snapshot has no PR creation times."),
    # ---------------- socio-technical layer (survey cohort; table built by run_pipeline.py --steps cohort) -------
    "proj_velocity": dict(
        title="Team milestone velocity (survey cohort)", table="cohort", target="y_velocity", kind="reg",
        prefixes=COHORT_PREFIXES, exclude=[],
        desc="Predicts the anonymous team's milestone pace (OUTCOME_VELOCITY: 0 = significantly delayed ... 3 = ahead of "
             "schedule) from the survey constructs (hum_*)."),
    "code_defect_risk": dict(
        title="Code Defect Risk (survey cohort)", table="cohort", target="y_defect", kind="clf",
        prefixes=COHORT_PREFIXES, exclude=[],
        desc="Predicts whether the project had 3 or more post-merge / build-breaking defects in the milestone "
             "(OUTCOME_BUGS, or mined bug-fix commits with --defect-label mined). The predicted probability is the "
             "Code Defect Risk Score (CDRS)."),
}


def select_features(df: pd.DataFrame, task: dict) -> list[str]:
    extra = tuple(C.EXTRA_FEATURE_PREFIXES) if task.get("use_human", True) else ()
    prefixes = tuple(task["prefixes"]) + extra
    if not task.get("use_human", True):
        prefixes = tuple(p for p in prefixes if p not in C.EXTRA_FEATURE_PREFIXES)
    cols = [c for c in df.columns if c.startswith(prefixes) and c not in task["exclude"]
            and pd.api.types.is_numeric_dtype(df[c]) and c != task["target"]]
    cols = [c for c in cols if df[c].notna().any() and df[c].nunique(dropna=True) > 1]
    return cols


def get_xy(df: pd.DataFrame, task: dict):
    d = df.dropna(subset=[task["target"]]).reset_index(drop=True)
    feats = select_features(d, task)
    return d, feats


def groups_of(d: pd.DataFrame) -> np.ndarray:
    if "team_code" in d:
        g = d["team_code"].astype(object).where(d["team_code"].notna(), None)
    elif "repo" in d:
        g = d["repo"].astype(object).where(d["repo"].notna(), None)
    else:
        g = pd.Series([None] * len(d))
    return np.array([x if x is not None else f"_na_{i}" for i, x in enumerate(g)])


def make_group_split(groups, seed=C.SEED, test=0.15, val=0.15):
    idx = np.arange(len(groups))
    gss = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    trv, te = next(gss.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    tr, va = next(gss2.split(trv, groups=np.asarray(groups)[trv]))
    return trv[tr], trv[va], te


def metrics(kind: str, y, pred, base_pred=None) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    out = {"n": int(len(y))}
    if kind == "clf":
        out["positive_rate"] = float(y.mean())
        out["accuracy"] = float(accuracy_score(y, pred > 0.5))
        out["f1"] = float(f1_score(y, pred > 0.5, zero_division=0))
        out["baseline_accuracy"] = float(max(y.mean(), 1 - y.mean()))
        if len(np.unique(y)) == 2:
            out["roc_auc"] = float(roc_auc_score(y, pred))
            out["avg_precision"] = float(average_precision_score(y, pred))
    else:
        out["rmse"] = float(np.sqrt(mean_squared_error(y, pred)))
        out["mae"] = float(mean_absolute_error(y, pred))
        out["r2"] = float(r2_score(y, pred))
        if base_pred is not None:
            out["baseline_rmse"] = float(np.sqrt(mean_squared_error(y, np.full_like(y, base_pred))))
    return out
