"""XGBoost: group-aware CV (grouped by repo), final fit, SHAP explanations."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from mmstv import config as C
from mmstv.models.common import TASKS, get_xy, groups_of, make_group_split, metrics


def _make(kind, pos_weight=1.0):
    p = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=2, reg_lambda=2.0, n_jobs=-1, tree_method="hist", random_state=C.SEED)
    if kind == "clf":
        return xgb.XGBClassifier(**p, scale_pos_weight=pos_weight, eval_metric="logloss")
    return xgb.XGBRegressor(**p)


def _predict(m, kind, X):
    return m.predict_proba(X)[:, 1] if kind == "clf" else m.predict(X)


def _pw(y):
    pos = max(float(np.sum(y == 1)), 1.0)
    return float(np.sum(y == 0)) / pos if pos else 1.0


def run_task(name: str, df: pd.DataFrame, n_splits: int = 5, verbose=True) -> dict | None:
    task = TASKS[name]
    d, feats = get_xy(df, task)
    kind = task["kind"]
    if len(d) < 30 or not feats:
        print(f"  skip {name}: only {len(d)} labelled rows") if verbose else None
        return None
    y = d[task["target"]].values.astype(float)
    if (kind == "clf" and len(np.unique(y)) < 2) or (kind == "reg" and np.std(y) < 1e-9):
        print(f"  skip {name}: target has no variation") if verbose else None
        return None
    X = d[feats]
    groups = groups_of(d)
    ng = len(set(groups))
    n_splits = max(2, min(n_splits, ng))
    oof = np.zeros(len(d))
    base = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = _make(kind, _pw(y[tr]))
        m.fit(X.iloc[tr], y[tr])
        oof[te] = _predict(m, kind, X.iloc[te])
        base[te] = y[tr].mean()
    cv = metrics(kind, y, oof, base_pred=None)
    if kind == "reg":
        cv["baseline_rmse"] = float(np.sqrt(np.mean((y - base) ** 2)))
    cv.update(n_splits=n_splits, n_features=len(feats), n_groups=ng)

    final = _make(kind, _pw(y))
    final.fit(X, y)
    out = C.MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    final.save_model(out / "model.json")
    (out / "features.json").write_text(json.dumps(feats))
    (out / "cv_metrics.json").write_text(json.dumps(cv, indent=2))
    pd.DataFrame({"unit_id": d["unit_id"], "y": y, "pred": oof}).to_parquet(out / "oof.parquet")

    try:
        import shap
        samp = X.sample(min(1500, len(X)), random_state=C.SEED)
        sv = shap.TreeExplainer(final).shap_values(samp)
        sv = np.asarray(sv)
        imp = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values(
            "mean_abs_shap", ascending=False)
        imp.to_csv(out / "importance.csv", index=False)
        pd.concat([samp.reset_index(drop=True),
                   pd.DataFrame(sv, columns=[f"shap__{c}" for c in feats])], axis=1).to_parquet(out / "shap_sample.parquet")
    except Exception as e:  # SHAP is optional: fall back to gain importance
        print("  SHAP failed, using gain importance:", e)
        g = final.get_booster().get_score(importance_type="gain")
        pd.DataFrame({"feature": list(g), "mean_abs_shap": list(g.values())}).sort_values(
            "mean_abs_shap", ascending=False).to_csv(out / "importance.csv", index=False)
    if verbose:
        print(f"  {name}: n={len(d)}  cv={ {k: round(v, 3) for k, v in cv.items() if isinstance(v, float)} }")
    return cv


def holdout(name: str, df: pd.DataFrame, split) -> dict:
    """Train on train+val rows and score on test rows of a given split, so XGB and GNN are compared fairly."""
    task = TASKS[name]
    d, feats = get_xy(df, task)
    tr, va, te = split
    trv = np.concatenate([tr, va])
    y = d[task["target"]].values.astype(float)
    m = _make(task["kind"], _pw(y[trv]))
    m.fit(d[feats].iloc[trv], y[trv])
    pred = _predict(m, task["kind"], d[feats].iloc[te])
    return metrics(task["kind"], y[te], pred, base_pred=y[trv].mean())
