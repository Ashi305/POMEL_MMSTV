"""Self-contained psychometric processing & anonymization pipeline for the MMSTV survey.

Reads the raw Google Form CSV export (`responses.csv`), strips all PII/URLs
(`Unnamed: 29` handles and `Unnamed: 30` repo URLs after factorizing teams into
anonymous `team_01`..`team_36` group IDs), computes reverse-scored items,
Cronbach's alpha reliability, Harman's single-factor PCA test, varimax EFA,
literature-grounded `hum_*` constructs, and Section S5 `y_*` ground-truth targets.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis, PCA

ALPHA_THRESHOLD = 0.70  # Nunnally (1978)

EXPECTED_ITEM_CODES = (
    "CONSENT",
    "ID_ROLE",
    "ID_SIZE",
    "ID_TEAM",
    "GENAI_FREQ",
    "GENAI_PROMPT_DETAIL",
    "GENAI_VERIFY_TIME",
    "GENAI_PASTE_RAW",
    "VROOM_E1",
    "VROOM_E2",
    "VROOM_E3",
    "VROOM_E4",
    "VROOM_I1",
    "VROOM_I2",
    "VROOM_I3",
    "VROOM_I4",
    "VROOM_V1",
    "VROOM_V2",
    "VROOM_V3",
    "MLQ_TRANS_1",
    "MLQ_TRANS_2",
    "MLQ_TRANS_3",
    "MLQ_PASSIVE_1",
    "SPAN_REVIEW_LOAD",
    "SPAN_BOTTLENECK",
    "SPAN_LEAD_RATIO",
    "OUTCOME_REWORK",
    "OUTCOME_BUGS",
    "OUTCOME_VELOCITY",
)

LIKERT_CODES = [
    "GENAI_FREQ",
    "GENAI_PROMPT_DETAIL",
    "GENAI_VERIFY_TIME",
    "GENAI_PASTE_RAW",
    "VROOM_E1",
    "VROOM_E2",
    "VROOM_E3",
    "VROOM_E4",
    "VROOM_I1",
    "VROOM_I2",
    "VROOM_I3",
    "VROOM_I4",
    "VROOM_V1",
    "VROOM_V2",
    "VROOM_V3",
    "MLQ_TRANS_1",
    "MLQ_TRANS_2",
    "MLQ_TRANS_3",
    "MLQ_PASSIVE_1",
    "SPAN_REVIEW_LOAD",
    "SPAN_BOTTLENECK",
]

REVERSE_CODES = {"GENAI_PASTE_RAW", "MLQ_PASSIVE_1"}

MULTI_ITEM_SCALES = {
    "VROOM_E": ["VROOM_E1", "VROOM_E2", "VROOM_E3", "VROOM_E4"],
    "VROOM_I": ["VROOM_I1", "VROOM_I2", "VROOM_I3", "VROOM_I4"],
    "VROOM_V": ["VROOM_V1", "VROOM_V2", "VROOM_V3"],
    "MLQ_TRANS": ["MLQ_TRANS_1", "MLQ_TRANS_2", "MLQ_TRANS_3"],
    "SPAN": ["SPAN_REVIEW_LOAD", "SPAN_BOTTLENECK"],
    "Verification_v": ["GENAI_VERIFY_TIME", "GENAI_PASTE_RAW"],
}

EFA_CONSTRUCTS = {
    "VROOM_E": ["VROOM_E1", "VROOM_E2", "VROOM_E3", "VROOM_E4"],
    "VROOM_I": ["VROOM_I1", "VROOM_I2", "VROOM_I3", "VROOM_I4"],
    "VROOM_V": ["VROOM_V1", "VROOM_V2", "VROOM_V3"],
    "MLQ_TRANS": ["MLQ_TRANS_1", "MLQ_TRANS_2", "MLQ_TRANS_3"],
    "SPAN": ["SPAN_REVIEW_LOAD", "SPAN_BOTTLENECK"],
    "Verification_v": ["GENAI_VERIFY_TIME", "GENAI_PASTE_RAW"],
}

OUTCOME_REWORK_MAP = {"< 10%": 0, "10% - 25%": 1, "26% - 50%": 2, "> 50%": 3}
OUTCOME_BUGS_MAP = {"0 bugs": 0, "1-2 bugs": 1, "3-5 bugs": 2, "More than 5 bugs": 3}
OUTCOME_VELOCITY_MAP = {
    "Significantly delayed": 0,
    "Slightly delayed": 1,
    "On schedule": 2,
    "Ahead of schedule": 3,
}

_PREFIX_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s*(?:[:\-–]|$)")


def _parse_likert(val: Any) -> float:
    if pd.isna(val):
        return float("nan")
    if isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
        return v if 1.0 <= v <= 5.0 else float("nan")
    m = re.search(r"[1-5]", str(val))
    return float(m.group(0)) if m else float("nan")


def _parse_yesno(val: Any) -> float:
    if pd.isna(val):
        return float("nan")
    s = str(val).strip().lower()
    if s.startswith("y") or s in {"1", "true"}:
        return 1.0
    if s.startswith("n") or s in {"0", "false"}:
        return 0.0
    return float("nan")


def _parse_team_size(val: Any) -> float:
    if pd.isna(val):
        return float("nan")
    m = re.search(r"(\d+)", str(val))
    return float(m.group(1)) if m else float("nan")


def map_columns(raw: pd.DataFrame) -> dict[str, str]:
    """Map raw CSV headers to canonical item codes; flag PII columns explicitly."""
    mapping: dict[str, str] = {}
    code_set = set(EXPECTED_ITEM_CODES)
    for col in raw.columns:
        s = str(col).strip()
        if s == "Unnamed: 29":
            mapping[col] = "_pii_handle"
            continue
        if s == "Unnamed: 30":
            mapping[col] = "_pii_repo_url"
            continue
        if s.lower() in {"timestamp", "zeitstempel", "marca temporal"}:
            mapping[col] = "timestamp"
            continue
        m = _PREFIX_RE.match(s)
        if m and m.group(1) in code_set:
            mapping[col] = m.group(1)
            continue
        # Fallback prefix match
        for code in EXPECTED_ITEM_CODES:
            if s.startswith(code):
                mapping[col] = code
                break
    return mapping


def parse_and_anonymize(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns by prefix, factorize team repo URLs to team_01..team_N, and drop all PII."""
    cmap = map_columns(raw)
    df = raw.rename(columns=cmap)
    keep_cols = [c for c in cmap.values()]
    df = df[keep_cols].loc[:, ~df[keep_cols].columns.duplicated()].copy()

    # Anonymize team grouping BEFORE dropping PII columns
    if "_pii_repo_url" in df.columns:
        codes, _ = pd.factorize(df["_pii_repo_url"].astype(str).str.strip(), sort=False)
        width = max(2, len(str(int(codes.max()) + 1)))
        df["team_code"] = [f"team_{c + 1:0{width}d}" if c >= 0 else "team_unknown" for c in codes]
    elif "ID_TEAM" in df.columns:
        clean_team = df["ID_TEAM"].fillna("").astype(str).str.strip()
        codes, _ = pd.factorize(clean_team, sort=False)
        df["team_code"] = [
            f"team_{c + 1:02d}" if t else f"solo_{i + 1:02d}"
            for i, (t, c) in enumerate(zip(clean_team, codes))
        ]
    else:
        df["team_code"] = [f"solo_{i + 1:02d}" for i in range(len(df))]

    # Immediately drop all PII columns (user handles, repo URLs, timestamps)
    df = df.drop(columns=[c for c in ("_pii_handle", "_pii_repo_url", "ID_TEAM", "timestamp") if c in df.columns])

    for col in LIKERT_CODES:
        if col in df.columns:
            df[col] = df[col].map(_parse_likert)

    if "SPAN_LEAD_RATIO" in df.columns:
        df["SPAN_LEAD_RATIO"] = df["SPAN_LEAD_RATIO"].map(_parse_yesno)

    if "ID_SIZE" in df.columns:
        df["ID_SIZE_NUM"] = df["ID_SIZE"].map(_parse_team_size)

    return df


def clean_responses(df: pd.DataFrame, keep_straightliners: bool = False) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter non-consenting respondents and optional straightliners."""
    log: dict[str, int] = {"n_raw": int(len(df))}
    d = df.copy()

    if "CONSENT" in d.columns:
        mask_consent = d["CONSENT"].astype(str).str.strip().str.lower().str.startswith("yes")
        log["dropped_no_consent"] = int((~mask_consent).sum())
        d = d.loc[mask_consent].copy()
    else:
        log["dropped_no_consent"] = 0

    present_likert = [c for c in LIKERT_CODES if c in d.columns]
    if present_likert:
        complete_mask = d[present_likert].notna().mean(axis=1) >= 0.80
        log["dropped_incomplete"] = int((~complete_mask).sum())
        d = d.loc[complete_mask].copy()
    else:
        log["dropped_incomplete"] = 0

    if not keep_straightliners and len(present_likert) >= 5:
        non_straight = d[present_likert].std(axis=1, ddof=0).fillna(0.0) > 0.0
        log["dropped_straightliners"] = int((~non_straight).sum())
        d = d.loc[non_straight].copy()
    else:
        log["dropped_straightliners"] = 0

    log["n_clean"] = int(len(d))
    return d.reset_index(drop=True), log


def apply_reverse_scoring(df: pd.DataFrame) -> pd.DataFrame:
    """Apply x_rev = 6 - x to GENAI_PASTE_RAW and MLQ_PASSIVE_1."""
    out = df.copy()
    for code in REVERSE_CODES:
        if code in out.columns:
            out[code] = 6.0 - out[code].astype(float)
    return out


def cronbach_alpha(items: pd.DataFrame) -> float:
    """Cronbach (1951): alpha = (K / (K - 1)) * (1 - sum(var_i) / var_total)."""
    sub = items.dropna()
    k = sub.shape[1]
    if k < 2 or len(sub) < 3:
        return float("nan")
    sum_var_i = float(sub.var(axis=0, ddof=1).sum())
    var_total = float(sub.sum(axis=1).var(ddof=1))
    if var_total <= 0.0:
        return float("nan")
    return float((k / (k - 1.0)) * (1.0 - sum_var_i / var_total))


def compute_reliability(scored: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for scale_name, cols in MULTI_ITEM_SCALES.items():
        present = [c for c in cols if c in scored.columns]
        if len(present) < 2:
            continue
        sub = scored[present].astype(float)
        alpha = cronbach_alpha(sub)
        scale_scores = sub.mean(axis=1)
        rows.append({
            "construct": scale_name,
            "items": present,
            "k": len(present),
            "n": int(sub.dropna().shape[0]),
            "alpha": None if np.isnan(alpha) else round(float(alpha), 4),
            "alpha_ok": None if np.isnan(alpha) else bool(alpha >= ALPHA_THRESHOLD),
            "mean": round(float(scale_scores.mean()), 4),
            "sd": round(float(scale_scores.std(ddof=1)), 4),
        })
    return rows


def harman_single_factor_test(scored: pd.DataFrame) -> dict[str, Any]:
    """PCA first-component variance share across all Likert items (CMB concern if > 0.50)."""
    cols = [c for c in LIKERT_CODES if c in scored.columns]
    x = scored[cols].dropna().astype(float)
    if len(x) < 10 or len(cols) < 3:
        return {"skipped": "too few observations or Likert columns"}
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0).replace(0.0, 1.0)
    pca = PCA(n_components=1, random_state=42).fit(z.values)
    share = float(pca.explained_variance_ratio_[0])
    return {
        "n": int(len(x)),
        "n_items": int(len(cols)),
        "first_factor_share": round(share, 4),
        "cmb_concern": bool(share > 0.50),
    }


def exploratory_factor_analysis(scored: pd.DataFrame, loading_threshold: float = 0.40) -> dict[str, Any]:
    """Varimax-rotated EFA across constructs; flags items with |loading| > 0.40 on >= 2 factors."""
    codes = [c for cols in EFA_CONSTRUCTS.values() for c in cols if c in scored.columns]
    x = scored[codes].dropna().astype(float)
    n_factors = len([k for k, cols in EFA_CONSTRUCTS.items() if any(c in scored.columns for c in cols)])
    if len(x) < max(30, len(codes) + 2) or n_factors < 2:
        return {"skipped": f"needs >= {max(30, len(codes) + 2)} complete rows, got {len(x)}"}
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0).replace(0.0, 1.0)
    fa = FactorAnalysis(n_components=n_factors, rotation="varimax", random_state=42).fit(z.values)
    loadings = pd.DataFrame(
        fa.components_.T,
        index=codes,
        columns=[f"F{i + 1}" for i in range(n_factors)],
    )
    cross_mask = (loadings.abs() > loading_threshold).sum(axis=1) >= 2
    cross_items = loadings.index[cross_mask].tolist()
    weak_items = loadings.index[loadings.abs().max(axis=1) < loading_threshold].tolist()
    return {
        "n": int(len(x)),
        "n_factors": int(n_factors),
        "loading_threshold": float(loading_threshold),
        "cross_loading_items": cross_items,
        "weak_items": weak_items,
        "primary_factor": loadings.abs().idxmax(axis=1).to_dict(),
        "loadings": loadings.round(4).to_dict(orient="index"),
    }


def extract_features_and_targets(scored: pd.DataFrame) -> pd.DataFrame:
    """Compute exact literature-grounded hum_* constructs and Section S5 y_* ground-truth targets."""
    out = pd.DataFrame(index=scored.index)
    out["team_code"] = scored["team_code"].astype(str)

    if "ID_ROLE" in scored.columns:
        out["role"] = scored["ID_ROLE"].astype(str)
        out["hum_is_lead_reviewer"] = (
            scored["ID_ROLE"].astype(str).str.contains("Lead", case=False, na=False).astype(float)
        )
    if "ID_SIZE_NUM" in scored.columns:
        out["hum_team_size"] = scored["ID_SIZE_NUM"].astype(float)

    # S2: Generative AI reliance & Verification Effort v = (GENAI_VERIFY_TIME + (6 - GENAI_PASTE_RAW) - 2.0) / 8.0
    out["hum_genai_freq"] = scored["GENAI_FREQ"].astype(float) / 5.0
    out["hum_prompt_detail"] = scored["GENAI_PROMPT_DETAIL"].astype(float) / 5.0
    # GENAI_PASTE_RAW is already reverse-scored (6 - x_raw) in `scored`
    out["hum_verify_effort"] = np.clip(
        (scored["GENAI_VERIFY_TIME"].astype(float) + scored["GENAI_PASTE_RAW"].astype(float) - 2.0) / 8.0,
        0.0,
        1.0,
    )

    # S3: Vroom Expectancy Theory (Vroom, 1964)
    out["hum_vroom_E"] = scored[["VROOM_E1", "VROOM_E2", "VROOM_E3", "VROOM_E4"]].mean(axis=1) / 5.0
    out["hum_vroom_I"] = scored[["VROOM_I1", "VROOM_I2", "VROOM_I3", "VROOM_I4"]].mean(axis=1) / 5.0
    out["hum_vroom_V"] = scored[["VROOM_V1", "VROOM_V2", "VROOM_V3"]].mean(axis=1) / 5.0
    out["hum_vroom_M"] = out["hum_vroom_E"] * out["hum_vroom_I"] * out["hum_vroom_V"]

    # S4: MLQ leadership & Span of Control
    out["hum_mlq_transformational"] = scored[["MLQ_TRANS_1", "MLQ_TRANS_2", "MLQ_TRANS_3"]].mean(axis=1) / 5.0
    # MLQ_PASSIVE_1 is already reverse-scored (6 - x_raw) in `scored` -> reverse-scored alignment
    out["hum_mlq_passive"] = scored["MLQ_PASSIVE_1"].astype(float) / 5.0
    out["hum_span_lead_ratio"] = scored["SPAN_LEAD_RATIO"].astype(float)
    span_components = pd.DataFrame({
        "review_load": scored["SPAN_REVIEW_LOAD"].astype(float) / 5.0,
        "bottleneck": scored["SPAN_BOTTLENECK"].astype(float) / 5.0,
        "lead_ratio": out["hum_span_lead_ratio"],
    })
    out["hum_span_of_control"] = span_components.mean(axis=1)

    # S5: Ground-truth targets (NEVER input features)
    if "OUTCOME_REWORK" in scored.columns:
        out["y_rework_ord"] = scored["OUTCOME_REWORK"].astype(str).str.strip().map(OUTCOME_REWORK_MAP)
    if "OUTCOME_BUGS" in scored.columns:
        out["y_bugs_ord"] = scored["OUTCOME_BUGS"].astype(str).str.strip().map(OUTCOME_BUGS_MAP)
        out["y_defect"] = np.where(out["y_bugs_ord"].notna(), (out["y_bugs_ord"] >= 2).astype(int), np.nan)
    if "OUTCOME_VELOCITY" in scored.columns:
        out["y_velocity_ord"] = scored["OUTCOME_VELOCITY"].astype(str).str.strip().map(OUTCOME_VELOCITY_MAP)

    return out


def process_survey(raw: pd.DataFrame, keep_straightliners: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full anonymization, cleaning, reverse scoring, reliability/validity tests, and feature extraction."""
    parsed = parse_and_anonymize(raw)
    cleaned, clean_log = clean_responses(parsed, keep_straightliners=keep_straightliners)
    scored = apply_reverse_scoring(cleaned)

    reliability = compute_reliability(scored)
    harman = harman_single_factor_test(scored)
    efa = exploratory_factor_analysis(scored)
    features_df = extract_features_and_targets(scored)

    report: dict[str, Any] = {
        "cleaning": clean_log,
        "n_teams": int(features_df["team_code"].nunique()),
        "alpha_threshold": ALPHA_THRESHOLD,
        "reliability": reliability,
        "scales_below_threshold": [r["construct"] for r in reliability if r["alpha_ok"] is False],
        "harman_single_factor": harman,
        "efa": efa,
        "outcome_summary": {
            "y_defect_positive_rate": round(float(features_df["y_defect"].mean()), 4)
            if "y_defect" in features_df.columns
            else None,
            "y_velocity_mean": round(float(features_df["y_velocity_ord"].mean()), 4)
            if "y_velocity_ord" in features_df.columns
            else None,
        },
        "descriptives": features_df.filter(regex="^(hum_|y_)").describe().round(4).to_dict(),
    }
    return features_df, report
