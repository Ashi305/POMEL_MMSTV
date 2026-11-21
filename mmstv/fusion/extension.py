"""Late fusion of the human (survey) layer with technical telemetry.

* `attach_human_features`   joins hum_* columns onto any technical table (developer level on `author`,
                             team level on `repo`). Several respondents per key are averaged first, so the
                             technical table never gains duplicate rows.
* `build_cohort`             builds the survey-cohort modelling table: survey constructs + the cohort's own
                             GitHub telemetry (coh_*), the Calibrated Project Velocity Index (PVI) and the
                             ground-truth labels for the socio-technical tasks.
* `fuse_public`              attaches survey features to the public DevGPT tables where developers/repos overlap.

XGBoost and the GNN include every hum_* column automatically (EXTRA_FEATURE_PREFIXES in mmstv/config.py).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from mmstv import config as C

TEAM_LEVEL = ["hum_mlq_transformational", "hum_mlq_passive", "hum_span_of_control", "hum_span_lead_ratio"]


def _key(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower()


def attach_human_features(tech: pd.DataFrame, human: pd.DataFrame, on: str = "author") -> pd.DataFrame:
    hum_cols = [c for c in human.columns if c.startswith("hum_")]
    bad = [c for c in human.columns if c not in (on, "author", "repo") and not c.startswith(("hum_", "y_", "role"))]
    if bad:
        raise ValueError(f"Human feature columns must start with 'hum_': {bad}")
    h = human.assign(_k=_key(human[on])).dropna(subset=["_k"]).groupby("_k")[hum_cols].mean()
    t = tech.assign(_k=_key(tech[on]))
    t = t.drop(columns=[c for c in hum_cols if c in t])
    out = t.merge(h, left_on="_k", right_index=True, how="left").drop(columns="_k")
    assert len(out) == len(tech)
    return out


def pvi(churn, v, floor: float = C.PVI_FLOOR):
    """Calibrated Project Velocity Index (paper eq. 6): ln(1 + churn * (floor + (1 - floor) * v))."""
    churn = np.asarray(churn, dtype=float)
    v = np.clip(np.asarray(v, dtype=float), 0, 1)
    return np.log1p(churn * (floor + (1 - floor) * v))


def pseudonym(x, salt: str) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return None
    return hashlib.sha256((salt + str(x).lower()).encode()).hexdigest()[:12]


def build_cohort(survey: pd.DataFrame, github: pd.DataFrame | None = None, defect_label: str = "survey",
                 salt: str = "mmstv", pseudonymize: bool = True) -> pd.DataFrame:
    """One row per survey respondent: hum_* + coh_* features, PVI, labels. Grouping key for CV = team repo."""
    s = survey.copy()
    s["author"], s["repo"] = _key(s["author"]), _key(s["repo"])
    # team-level perception of leadership/structure = mean over the team's respondents (less individual noise)
    for c in [c for c in TEAM_LEVEL if c in s]:
        s[c.replace("hum_", "hum_team_")] = s.groupby("repo")[c].transform("mean")
    s["hum_team_respondents"] = s.groupby("repo")["author"].transform("size")
    if github is not None and len(github):
        g = github.copy()
        g["author"], g["repo"] = _key(g["author"]), _key(g["repo"])
        s = s.merge(g, on=["repo", "author"], how="left")
        # respondents with no commits/PRs of their own still get their team's repo-level telemetry
        repo_cols = [c for c in g.columns if c.startswith("coh_repo_")]
        team = g.groupby("repo")[repo_cols].first()
        for c in repo_cols:
            s[c] = s[c].fillna(s["repo"].map(team[c]))
        s["coh_matched"] = s["coh_commits"].notna().astype(int)
    else:
        s["churn_total"] = np.nan
    v = s["hum_verify_effort"]
    s["raw_log_churn"] = np.log1p(s["churn_total"])
    s["pvi"] = pvi(s["churn_total"], v)
    if defect_label == "mined":
        if "coh_repo_postmerge_fix_commits" not in s:
            raise ValueError("defect_label='mined' needs GitHub telemetry (scripts/fetch_team_repos.py)")
        s["y_defect"] = np.where(s["coh_repo_postmerge_fix_commits"].notna(),
                                 (s["coh_repo_postmerge_fix_commits"] >= 3).astype(float), np.nan)
        # the label is built from these columns, so they must not also be features
        s = s.rename(columns={"coh_repo_postmerge_fix_commits": "label_postmerge_fix_commits",
                              "coh_repo_fix_commit_share": "label_fix_commit_share",
                              "coh_fix_commits": "label_fix_commits", "coh_fix_commit_share": "label_own_fix_share"})
    s["defect_label_source"] = defect_label
    if pseudonymize:
        s["author"] = s["author"].map(lambda x: pseudonym(x, salt))
        s["repo"] = s["repo"].map(lambda x: pseudonym(x, salt))
    s["unit_id"] = s["repo"].astype(str) + ":" + s["author"].astype(str)
    return s.reset_index(drop=True)


def fuse_public(chats: pd.DataFrame | None, prs: pd.DataFrame | None, survey: pd.DataFrame) -> dict:
    """Attach survey features to DevGPT tables (developer level for chats, team level for PRs) and report overlap."""
    out = {}
    if chats is not None and "author" in chats:
        f = attach_human_features(chats, survey, on="author")
        out["chats"] = f
        out["chats_matched"] = int(f.filter(like="hum_").notna().any(axis=1).sum())
    if prs is not None and "repo" in prs:
        f = attach_human_features(prs, survey, on="repo")
        out["prs"] = f
        out["prs_matched"] = int(f.filter(like="hum_").notna().any(axis=1).sum())
    return out
