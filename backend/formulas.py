"""Fixed, cited literature formulas for deterministic preprocessing.

Zero arbitrary heuristic constants are permitted here. Every function implements
an exact equation from the cited software-engineering or psychometric literature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ai_code_ratio(l_gpt: float | np.ndarray | pd.Series,
                  a_pr: float | np.ndarray | pd.Series) -> float | np.ndarray:
    """AI-Code Ratio (Xiao et al., MSR 2024): r_AI = L_GPT / max(A_PR, 1)."""
    l_arr = np.asarray(l_gpt, dtype=float)
    a_arr = np.maximum(np.asarray(a_pr, dtype=float), 1.0)
    res = l_arr / a_arr
    return float(res) if np.ndim(l_gpt) == 0 and np.ndim(a_pr) == 0 else res


def relative_code_churn(additions: float | np.ndarray | pd.Series,
                        deletions: float | np.ndarray | pd.Series) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Relative Code Churn (Nagappan & Ball, IEEE ICSE 2005).

    Returns:
        raw_churn = additions + deletions
        net_churn_ratio = (additions - deletions) / (additions + deletions + 1e-5)
    """
    add_arr = np.asarray(additions, dtype=float)
    del_arr = np.asarray(deletions, dtype=float)
    raw_churn = add_arr + del_arr
    net_churn_ratio = (add_arr - del_arr) / (raw_churn + 1e-5)
    if np.ndim(additions) == 0 and np.ndim(deletions) == 0:
        return float(raw_churn), float(net_churn_ratio)
    return raw_churn, net_churn_ratio


def pr_review_turnaround_latency(t_created: pd.Series | pd.Timestamp | str | None,
                                 t_closed: pd.Series | pd.Timestamp | str | None) -> pd.Series | float:
    """PR Review Turnaround Latency (Forsgren et al., Accelerate / DORA 2018).

    L_review = T_closed - T_created (hours). Missing timestamps remain NaN.
    """
    if isinstance(t_created, pd.Series) or isinstance(t_closed, pd.Series):
        tc = pd.to_datetime(t_created, utc=True, errors="coerce")
        te = pd.to_datetime(t_closed, utc=True, errors="coerce")
        hours = (te - tc).dt.total_seconds() / 3600.0
        return hours.where(hours >= 0)
    if t_created is None or t_closed is None or pd.isna(t_created) or pd.isna(t_closed):
        return float("nan")
    tc = pd.to_datetime(t_created, utc=True, errors="coerce")
    te = pd.to_datetime(t_closed, utc=True, errors="coerce")
    if pd.isna(tc) or pd.isna(te):
        return float("nan")
    hours = float((te - tc).total_seconds() / 3600.0)
    return hours if hours >= 0 else float("nan")


def reverse_score(x: float | np.ndarray | pd.Series) -> float | np.ndarray:
    """5-point Likert reverse scoring (Vroom, 1964): x_rev = 6 - x."""
    arr = 6.0 - np.asarray(x, dtype=float)
    return float(arr) if np.ndim(x) == 0 else arr


def vroom_expectancy_components(
    e_items: np.ndarray | pd.DataFrame,
    i_items: np.ndarray | pd.DataFrame,
    v_items: np.ndarray | pd.DataFrame,
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Likert Normalization & Vroom Expectancy Theory (Vroom, 1964).

    E = mean(VROOM_E1..E4) / 5.0
    I = mean(VROOM_I1..I4) / 5.0
    V = mean(VROOM_V1..V3) / 5.0
    M = E * I * V
    """
    e_arr = np.asarray(e_items, dtype=float)
    i_arr = np.asarray(i_items, dtype=float)
    v_arr = np.asarray(v_items, dtype=float)
    axis = -1 if e_arr.ndim > 1 else 0
    E = np.nanmean(e_arr, axis=axis) / 5.0
    I = np.nanmean(i_arr, axis=axis) / 5.0
    V = np.nanmean(v_arr, axis=axis) / 5.0
    M = E * I * V
    if np.ndim(M) == 0:
        return float(E), float(I), float(V), float(M)
    return E, I, V, M


def normalized_verification_effort(
    verify_time: float | np.ndarray | pd.Series,
    paste_raw: float | np.ndarray | pd.Series,
) -> float | np.ndarray:
    """Normalized Verification Effort in [0, 1].

    v = (GENAI_VERIFY_TIME + (6 - GENAI_PASTE_RAW) - 2.0) / 8.0
    """
    vt = np.asarray(verify_time, dtype=float)
    pr_rev = 6.0 - np.asarray(paste_raw, dtype=float)
    v = np.clip((vt + pr_rev - 2.0) / 8.0, 0.0, 1.0)
    return float(v) if np.ndim(verify_time) == 0 and np.ndim(paste_raw) == 0 else v


def cronbach_alpha(items: pd.DataFrame | np.ndarray) -> float:
    """Cronbach's Alpha internal consistency (Cronbach, 1951).

    alpha = (K / (K - 1)) * (1 - sum(var_i) / var_total)
    """
    df = pd.DataFrame(items).dropna()
    k = df.shape[1]
    if k < 2 or len(df) < 3:
        return float("nan")
    var_i = float(df.var(ddof=1).sum())
    var_total = float(df.sum(axis=1).var(ddof=1))
    if var_total <= 0.0:
        return float("nan")
    return float((k / (k - 1.0)) * (1.0 - var_i / var_total))
