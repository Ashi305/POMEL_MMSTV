"""Socio-technical evaluation of the survey cohort (roadmap Phase 3-4, paper hypotheses H2-H6).

* `uplift`           technical-only vs human-only vs fused XGBoost under repeated team-grouped CV (H6)
* `hypothesis_tests` Spearman correlations and OLS with team-clustered standard errors (H2-H5)
* `pvi_validation`   does the Calibrated Project Velocity Index track reported velocity better than raw churn?
* `fit_cdrs`         interpretable logistic CDRS of paper eq. (7)-(8); coefficients estimated, never hand-set

All outputs go to models_out/socio_technical/. Everything is computed from the cohort table; if a quantity
cannot be estimated (too few rows, no variation) it is reported as skipped rather than filled in.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from mmstv import config as C
from mmstv.models.common import TASKS, get_xy, metrics

OUT = C.MODELS / "socio_technical"


# ------------------------------------------------------------------ helpers
def _group_folds(groups: np.ndarray, k: int, seed: int):
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    fold_of = {g: i % k for i, g in enumerate(ug)}
    f = np.array([fold_of[g] for g in groups])
    for i in range(k):
        yield np.where(f != i)[0], np.where(f == i)[0]


def _cv_predict(d, feats, kind, groups, k, seed):
    from mmstv.models.xgb_model import _make, _predict, _pw
    y = d["_y"].values.astype(float)
    oof = np.full(len(d), np.nan)
    for tr, te in _group_folds(groups, k, seed):
        if kind == "clf" and len(np.unique(y[tr])) < 2:
            continue
        m = _make(kind, _pw(y[tr]))
        m.fit(d[feats].iloc[tr], y[tr])
        oof[te] = _predict(m, kind, d[feats].iloc[te])
    return oof


def _score(kind, y, p):
    ok = ~np.isnan(p)
    m = metrics(kind, y[ok], p[ok], base_pred=float(np.mean(y[ok])))
    return m.get("roc_auc", np.nan) if kind == "clf" else m["r2"], m


# ------------------------------------------------------------------ H6: uplift
def uplift(cohort: pd.DataFrame, task_name: str, repeats: int = 20, k: int = 5) -> dict:
    task = TASKS[task_name]
    d, feats_all = get_xy(cohort, task)
    if len(d) < 30:
        return {"task": task_name, "skipped": f"only {len(d)} labelled respondents (need >= 30)"}
    groups = d["team_code"].astype(str).values if "team_code" in d else d["repo"].astype(str).values
    k = max(2, min(k, len(np.unique(groups))))
    kind = task["kind"]
    y = d[task["target"]].values.astype(float)
    if (kind == "clf" and len(np.unique(y)) < 2) or np.std(y) < 1e-9:
        return {"task": task_name, "skipped": "target has no variation"}
    d = d.assign(_y=y)
    sets = {"technical": [f for f in feats_all if not f.startswith("hum_")],
            "human": [f for f in feats_all if f.startswith("hum_")],
            "fused": feats_all}
    metric = "roc_auc" if kind == "clf" else "r2"
    res = {"task": task_name, "metric": metric, "n": int(len(d)), "n_teams": int(len(np.unique(groups))),
           "folds": k, "repeats": repeats, "n_features": {s: len(f) for s, f in sets.items()}, "scores": {}}
    per = {s: [] for s in sets}
    for r in range(repeats):
        for s, f in sets.items():
            if f:
                per[s].append(_score(kind, y, _cv_predict(d, f, kind, groups, k, C.SEED + r))[0])
    for s, v in per.items():
        if v:
            res["scores"][s] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
    if per["technical"] and per["fused"]:
        diff = np.array(per["fused"]) - np.array(per["technical"])
        res["fused_minus_technical"] = {"mean": float(diff.mean()), "sd": float(diff.std(ddof=1)),
                                        "share_of_repeats_fused_better": float((diff > 0).mean())}
    return res


# ------------------------------------------------------------------ H2-H5
def _spearman(d, x, y):
    s = d[[x, y]].dropna()
    if len(s) < 10 or s[x].nunique() < 2 or s[y].nunique() < 2:
        return None
    r, p = stats.spearmanr(s[x], s[y])
    return {"x": x, "y": y, "rho": float(r), "p": float(p), "n": int(len(s))}


def ols_clustered(d: pd.DataFrame, y: str, xs: list[str], cluster: str = "team_code") -> dict | None:
    """OLS on standardised predictors with cluster-robust (CR1) standard errors by team."""
    s = d[[y, cluster] + xs].dropna()
    G = s[cluster].nunique()
    if len(s) < len(xs) + 10 or G < 5:
        return None
    Z = (s[xs] - s[xs].mean()) / s[xs].std(ddof=0).replace(0, 1)
    X = np.column_stack([np.ones(len(s)), Z.values])
    Y = s[y].values.astype(float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    u = Y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for _, idx in s.groupby(cluster).indices.items():
        sg = X[idx].T @ u[idx]
        meat += np.outer(sg, sg)
    n, kx = X.shape
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - kx))
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=G - 1)
    r2 = 1 - (u ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
    return {"y": y, "n": int(n), "clusters": int(G), "r2": float(r2),
            "coef": {name: {"beta_std": float(b), "se": float(e), "p": float(pp)}
                     for name, b, e, pp in zip(["const"] + xs, beta, se, p)}}


def hypothesis_tests(c: pd.DataFrame) -> dict:
    H = {}
    H["H2_motivation"] = [r for r in (_spearman(c, "hum_vroom_M", "hum_verify_effort"),
                                      _spearman(c, "hum_vroom_M", "y_rework")) if r]
    H["H3_instrumentality"] = {"spearman": _spearman(c, "hum_vroom_I", "y_bugs"),
                               "ols_y_bugs_on_E_I_V": ols_clustered(c, "y_bugs", ["hum_vroom_E", "hum_vroom_I", "hum_vroom_V"])}
    H["H4_leadership"] = {"spearman": [r for r in (_spearman(c, "hum_team_mlq_transformational", "y_bugs"),
                                                   _spearman(c, "hum_team_mlq_passive", "y_bugs")) if r],
                          "ols": ols_clustered(c, "y_bugs", ["hum_team_mlq_transformational", "hum_team_mlq_passive"])}
    span = [_spearman(c, "hum_team_span_of_control", "y_bugs"), _spearman(c, "hum_team_span_of_control", "y_velocity")]
    for obj in ("coh_repo_review_latency_h", "coh_repo_top_reviewer_share", "coh_repo_prs_per_reviewer"):
        if obj in c:
            span += [_spearman(c, obj, "y_bugs"), _spearman(c, obj, "hum_team_span_of_control")]
    H["H5_span_of_control"] = [r for r in span if r]
    return H


def pvi_validation(c: pd.DataFrame, n_boot: int = 2000) -> dict:
    group_col = "team_code" if "team_code" in c else "repo"
    s = c[["pvi", "raw_log_churn", "y_velocity", group_col]].dropna()
    if len(s) < 15:
        return {"skipped": f"only {len(s)} respondents with churn, verification effort and velocity"}
    r_pvi = stats.spearmanr(s["pvi"], s["y_velocity"])[0]
    r_raw = stats.spearmanr(s["raw_log_churn"], s["y_velocity"])[0]
    rng = np.random.default_rng(C.SEED)
    teams = s[group_col].unique()
    diffs = []
    for _ in range(n_boot):                       # cluster bootstrap over teams
        pick = rng.choice(teams, len(teams), replace=True)
        b = pd.concat([s[s[group_col] == t] for t in pick])
        if b["y_velocity"].nunique() > 1:
            diffs.append(stats.spearmanr(b["pvi"], b["y_velocity"])[0] - stats.spearmanr(b["raw_log_churn"], b["y_velocity"])[0])
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan)
    return {"n": int(len(s)), "rho_pvi_velocity": float(r_pvi), "rho_raw_churn_velocity": float(r_raw),
            "difference": float(r_pvi - r_raw), "ci95_team_bootstrap": [float(lo), float(hi)]}


CDRS_TERMS = {"hum_genai_freq": "AI reliance r", "unverified": "1 - v", "hum_team_span_of_control": "span-of-control load S",
              "hum_team_mlq_transformational": "transformational leadership L_T", "hum_team_mlq_passive": "passive leadership L_P"}


def fit_cdrs(c: pd.DataFrame) -> dict:
    """Logistic CDRS of eq. (7)-(8). Predictors standardised; coefficients from L2-regularised logistic regression."""
    from sklearn.linear_model import LogisticRegression
    d = c.assign(unverified=1 - c["hum_verify_effort"])
    cols = [k for k in CDRS_TERMS if k in d]
    s = d[cols + ["y_defect"]].dropna()
    if len(s) < 30 or s["y_defect"].nunique() < 2:
        return {"skipped": f"needs >= 30 labelled respondents with both outcomes, got {len(s)}"}
    mu, sd = s[cols].mean(), s[cols].std(ddof=0).replace(0, 1)
    m = LogisticRegression(C=1.0, max_iter=1000).fit((s[cols] - mu) / sd, s["y_defect"])
    return {"n": int(len(s)), "positive_rate": float(s["y_defect"].mean()), "intercept": float(m.intercept_[0]),
            "coef": {k: float(b) for k, b in zip(cols, m.coef_[0])}, "mean": mu.to_dict(), "sd": sd.to_dict(),
            "labels": {k: CDRS_TERMS[k] for k in cols}}


def run_all(cohort: pd.DataFrame, repeats: int = 20, verbose: bool = True) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    team_col = "team_code" if "team_code" in cohort else "repo"
    res = {"n_respondents": int(len(cohort)), "n_teams": int(cohort[team_col].nunique()),
           "uplift": {t: uplift(cohort, t, repeats) for t in ("proj_velocity", "code_defect_risk")},
           "hypotheses": hypothesis_tests(cohort), "pvi_validation": pvi_validation(cohort), "cdrs_logistic": fit_cdrs(cohort)}
    (OUT / "benchmark.json").write_text(json.dumps(res, indent=2, default=float))
    if res["cdrs_logistic"].get("coef"):
        (OUT / "cdrs_model.json").write_text(json.dumps(res["cdrs_logistic"], indent=2))
    if verbose:
        for t, u in res["uplift"].items():
            if "skipped" in u:
                print(f"  {t}: skipped ({u['skipped']})")
            else:
                sc = {s: round(v["mean"], 3) for s, v in u["scores"].items()}
                print(f"  {t} ({u['metric']}, n={u['n']}, teams={u['n_teams']}): {sc}")
        print("  PVI validation:", {k: v for k, v in res["pvi_validation"].items() if k != "ci95_team_bootstrap"})
    return res
