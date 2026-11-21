"""Psychometric processing of the MMSTV survey: parse -> clean -> reverse-score -> reliability -> validity -> hum_* features.

Nothing here invents data. Every number is computed from the responses that are passed in.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from mmstv.survey.instrument import BY_CODE, CONSTRUCTS, LIKERT_CODES, ORDINAL, REVERSED, SINGLE_FEATURES

ALPHA_OK = 0.70          # Nunnally (1978) acceptance threshold
CODE_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]+[A-Z0-9])\s*[:\-–]")


# ------------------------------------------------------------------ parsing
def map_columns(raw: pd.DataFrame) -> dict[str, str]:
    """Map exported Google-Form column titles ('VROOM_E1: When ...') to item codes."""
    out = {}
    for col in raw.columns:
        m = CODE_RE.match(str(col))
        code = m.group(1) if m else str(col).strip()
        if code in BY_CODE:
            out[col] = code
        elif str(col).strip().lower() in ("timestamp", "zeitstempel", "marca temporal"):
            out[col] = "timestamp"
        elif str(col).strip().upper().startswith("CONSENT"):
            out[col] = "consent"
    return out


def _likert(v):
    if pd.isna(v):
        return np.nan
    m = re.search(r"[1-5]", str(v))
    return float(m.group(0)) if m else np.nan


def normalize_repo(v) -> str | None:
    """'https://github.com/Org/Repo.git' / 'github.com/org/repo' / 'org/repo' -> 'org/repo' (lower case)."""
    if pd.isna(v) or not str(v).strip():
        return None
    s = str(v).strip().lower()
    s = re.sub(r"^(https?://)?(www\.)?github\.com/", "", s)
    s = s.split("?")[0].split("#")[0].strip("/")
    s = re.sub(r"\.git$", "", s)
    parts = [p for p in s.split("/") if p]
    return "/".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else None)


def normalize_handle(v) -> str | None:
    if pd.isna(v) or not str(v).strip():
        return None
    s = str(v).strip().lower()
    s = re.sub(r"^(https?://)?(www\.)?github\.com/", "", s).lstrip("@").strip("/")
    return s.split("/")[0] or None


def parse_responses(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per response with item-code columns, numeric Likert values and normalised join keys."""
    cmap = map_columns(raw)
    missing_ids = [c for c in ("ID_GH", "ID_REPO") if c not in cmap.values()]
    if missing_ids:
        raise ValueError(f"Survey export is missing the join-key questions {missing_ids}. "
                         "Question titles must start with their item code, e.g. 'ID_GH: GitHub username'.")
    df = raw.rename(columns=cmap)[[c for c in cmap.values()]].copy()
    df = df.loc[:, ~df.columns.duplicated()]
    for c in LIKERT_CODES:
        if c in df:
            df[c] = df[c].map(_likert)
    if "SPAN_LEAD_RATIO" in df:
        df["SPAN_LEAD_RATIO"] = df["SPAN_LEAD_RATIO"].map(
            lambda v: np.nan if pd.isna(v) else 1.0 if str(v).strip().lower().startswith("y") else 0.0)
    for c, mapping in ORDINAL.items():
        if c in df:
            df[c] = df[c].map(lambda v: mapping.get(str(v).strip(), np.nan) if pd.notna(v) else np.nan)
    df["author"] = df["ID_GH"].map(normalize_handle)
    df["repo"] = df["ID_REPO"].map(normalize_repo)
    if "timestamp" in df:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


# ------------------------------------------------------------------ cleaning
def clean(df: pd.DataFrame, drop_straightliners: bool = True, min_likert_answered: float = 0.8) -> tuple[pd.DataFrame, dict]:
    log = {"n_raw": int(len(df))}
    likert = [c for c in LIKERT_CODES if c in df]
    d = df
    if "consent" in d:                                     # only respondents who explicitly agreed
        d = d[d["consent"].astype(str).str.strip().str.lower().str.startswith("yes")]
        log["dropped_no_consent"] = int(len(df) - len(d))
    n = len(d)
    d = d[d["author"].notna() & d["repo"].notna()].copy()
    log["dropped_missing_keys"] = int(n - len(d))
    if "timestamp" in d:                                   # keep a respondent's latest submission
        d = d.sort_values("timestamp")
    n = len(d)
    d = d.drop_duplicates(subset=["author", "repo"], keep="last")
    log["dropped_duplicates"] = int(n - len(d))
    n = len(d)
    d = d[d[likert].notna().mean(1) >= min_likert_answered]
    log["dropped_incomplete"] = int(n - len(d))
    if drop_straightliners and len(likert) >= 5:
        n = len(d)
        d = d[d[likert].std(1, ddof=0).fillna(0) > 0]
        log["dropped_straightliners"] = int(n - len(d))
    log["n_clean"] = int(len(d))
    return d.reset_index(drop=True), log


def reverse_score(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in REVERSED:
        if c in d:
            d[c] = 6 - d[c]
    return d


# ------------------------------------------------------------------ reliability & validity
def cronbach_alpha(items: pd.DataFrame) -> float:
    x = items.dropna()
    k = x.shape[1]
    if k < 2 or len(x) < 3:
        return float("nan")
    var_items = x.var(ddof=1).sum()
    var_total = x.sum(1).var(ddof=1)
    return float(k / (k - 1) * (1 - var_items / var_total)) if var_total > 0 else float("nan")


def alpha_if_deleted(items: pd.DataFrame) -> dict:
    if items.shape[1] < 3:
        return {}
    return {c: cronbach_alpha(items.drop(columns=c)) for c in items.columns}


def reliability_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for con, codes in CONSTRUCTS.items():
        codes = [c for c in codes if c in d]
        if not codes:
            continue
        x = d[codes]
        scale = x.mean(1)
        rows.append(dict(construct=con, items=len(codes), alpha=cronbach_alpha(x) if len(codes) >= 2 else np.nan,
                         alpha_ok=(cronbach_alpha(x) >= ALPHA_OK) if len(codes) >= 2 else None,
                         mean=float(scale.mean()), sd=float(scale.std(ddof=1)), n=int(x.dropna().shape[0]),
                         alpha_if_deleted=alpha_if_deleted(x)))
    return pd.DataFrame(rows)


def efa(d: pd.DataFrame, constructs=("vroom_E", "vroom_I", "vroom_V", "mlq_transformational", "span_of_control"),
        min_n: int = 30) -> dict:
    """Exploratory factor analysis (maximum-likelihood FA with varimax rotation) on standardised items."""
    from sklearn.decomposition import FactorAnalysis
    codes = [c for con in constructs for c in CONSTRUCTS.get(con, []) if c in d]
    x = d[codes].dropna()
    if len(x) < max(min_n, len(codes) + 2):
        return {"skipped": f"needs at least {max(min_n, len(codes) + 2)} complete responses, got {len(x)}"}
    z = (x - x.mean()) / x.std(ddof=0).replace(0, 1)
    k = len([c for c in constructs if any(i in d for i in CONSTRUCTS.get(c, []))])
    fa = FactorAnalysis(n_components=k, rotation="varimax", random_state=42).fit(z.values)
    L = pd.DataFrame(fa.components_.T, index=codes, columns=[f"F{i + 1}" for i in range(k)])
    primary = L.abs().idxmax(1)
    # an item "cross-loads" if its second-highest absolute loading is >= 0.32 (Tabachnick & Fidell)
    second = L.abs().apply(lambda r: r.sort_values(ascending=False).iloc[1] if len(r) > 1 else 0, axis=1)
    item_con = {c: con for con in constructs for c in CONSTRUCTS.get(con, [])}
    return {"n": int(len(x)), "n_factors": k, "loadings": L.round(3).to_dict(orient="index"),
            "primary_factor": primary.to_dict(), "cross_loading_items": second[second >= 0.32].index.tolist(),
            "weak_items": L.abs().max(1)[L.abs().max(1) < 0.40].index.tolist(),
            "item_construct": item_con}


def harman_single_factor(d: pd.DataFrame) -> dict:
    """Common-method-bias check: share of variance explained by the first unrotated component (< 50% is acceptable)."""
    codes = [c for c in LIKERT_CODES if c in d]
    x = d[codes].dropna()
    if len(x) < 10 or len(codes) < 3:
        return {"skipped": "too few responses"}
    z = ((x - x.mean()) / x.std(ddof=0).replace(0, 1)).values
    ev = np.linalg.eigvalsh(np.corrcoef(z, rowvar=False))[::-1]
    share = float(ev[0] / ev.sum())
    return {"first_factor_share": share, "cmb_concern": share >= 0.5}


# ------------------------------------------------------------------ features
def _scale(d, con):
    codes = [c for c in CONSTRUCTS.get(con, []) if c in d]
    return d[codes].mean(1) if codes else pd.Series(np.nan, index=d.index)


def compute_features(d: pd.DataFrame) -> pd.DataFrame:
    """hum_* features (paper eq. 3-5) and outcome labels. Expects reverse-scored items."""
    out = pd.DataFrame({"author": d["author"], "repo": d["repo"]})
    out["hum_vroom_E"] = _scale(d, "vroom_E") / 5.0
    out["hum_vroom_I"] = _scale(d, "vroom_I") / 5.0
    out["hum_vroom_V"] = _scale(d, "vroom_V") / 5.0
    out["hum_vroom_M"] = out["hum_vroom_E"] * out["hum_vroom_I"] * out["hum_vroom_V"]
    out["hum_mlq_transformational"] = _scale(d, "mlq_transformational") / 5.0
    out["hum_mlq_passive"] = _scale(d, "mlq_passive") / 5.0            # higher = more passive leadership
    out["hum_span_of_control"] = _scale(d, "span_of_control") / 5.0
    if "SPAN_LEAD_RATIO" in d:
        out["hum_span_lead_ratio"] = d["SPAN_LEAD_RATIO"]
    # verification effort v in [0, 1]: mean of (x' - 1) / 4 over reverse-scored items (eq. 5)
    vcodes = [c for c in CONSTRUCTS.get("verify_effort", []) if c in d]
    out["hum_verify_effort"] = ((d[vcodes] - 1) / 4).mean(1) if vcodes else np.nan
    for code, name in SINGLE_FEATURES.items():
        if code in d:
            out[name] = d[code] / 5.0
    if "ID_SIZE" in d:
        out["hum_team_size"] = pd.to_numeric(d["ID_SIZE"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    if "ID_ROLE" in d:
        out["role"] = d["ID_ROLE"]
        out["hum_is_lead_reviewer"] = d["ID_ROLE"].astype(str).str.contains("Lead", case=False).astype(float)
    # outcome labels (not features: no hum_ prefix)
    for code, name in (("OUTCOME_REWORK", "y_rework"), ("OUTCOME_BUGS", "y_bugs"), ("OUTCOME_VELOCITY", "y_velocity")):
        if code in d:
            out[name] = d[code]
    if "y_bugs" in out:
        out["y_defect"] = np.where(out["y_bugs"].notna(), (out["y_bugs"] >= 2).astype(float), np.nan)   # >= 3 bugs
    return out


def process(raw: pd.DataFrame, drop_straightliners: bool = True) -> tuple[pd.DataFrame, dict]:
    parsed = parse_responses(raw)
    cleaned, log = clean(parsed, drop_straightliners=drop_straightliners)
    scored = reverse_score(cleaned)
    rel = reliability_table(scored)
    feats = compute_features(scored)
    report = {
        "cleaning": log,
        "items_found": [c for c in BY_CODE if c in parsed],
        "items_missing": [c for c in BY_CODE if c not in parsed],
        "reliability": rel.to_dict(orient="records"),
        "scales_below_threshold": rel.loc[rel["alpha_ok"] == False, "construct"].tolist() if len(rel) else [],  # noqa: E712
        "efa": efa(scored),
        "harman": harman_single_factor(scored),
        "n_teams": int(feats["repo"].nunique()),
        "descriptives": feats.filter(regex="^(hum_|y_)").describe().round(4).to_dict(),
    }
    return feats, report
