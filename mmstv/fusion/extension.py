"""Anonymous survey cohort construction and optional PVI calculations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mmstv import config as C

TEAM_LEVEL = ["hum_mlq_transformational", "hum_mlq_passive", "hum_span_of_control", "hum_span_lead_ratio"]


def _key(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower()


def pvi(churn, v, floor: float = C.PVI_FLOOR):
    """Calibrated Project Velocity Index (paper eq. 6): ln(1 + churn * (floor + (1 - floor) * v))."""
    churn = np.asarray(churn, dtype=float)
    v = np.clip(np.asarray(v, dtype=float), 0, 1)
    return np.log1p(churn * (floor + (1 - floor) * v))


def build_cohort(survey: pd.DataFrame, github: pd.DataFrame | None = None, defect_label: str = "survey",
                 salt: str = "mmstv", pseudonymize: bool = True) -> pd.DataFrame:
    """One row per anonymous survey respondent. Team code is the only grouping key."""
    s = survey.copy()
    if "team_code" not in s:
        raise ValueError("Anonymous survey cohort requires the team_code column")
    s["team_code"] = _key(s["team_code"])
    # team-level perception of leadership/structure = mean over the team's respondents (less individual noise)
    for c in [c for c in TEAM_LEVEL if c in s]:
        s[c.replace("hum_", "hum_team_")] = s.groupby("team_code")[c].transform("mean")
    s["hum_team_respondents"] = s.groupby("team_code")["team_code"].transform("size")
    s["raw_log_churn"] = np.nan
    s["pvi"] = np.nan
    s["defect_label_source"] = defect_label
    s["unit_id"] = s["team_code"].astype(str) + ":" + s.groupby("team_code").cumcount().add(1).astype(str)
    return s.reset_index(drop=True)


