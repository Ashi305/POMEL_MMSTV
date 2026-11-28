"""Stage 2 — Behavioral Alignment, Late Fusion, XGBoost + Tree SHAP & Archetype Diagnostics.

Loads the real anonymized cohort dataset (`data/processed/survey_features.parquet`, 154
responses across 36 anonymous teams `team_01`..`team_36`), optionally appends any live
Section S5 submissions from `data/validated_cohort_responses.csv`, maps each profile
to Stage-1 DevGPT+GHArchive empirical priors, trains:
  1. `cdrs_model` (XGBClassifier predicting `y_defect` = P(OUTCOME_BUGS >= 3 | X))
  2. `pvi_model`  (XGBRegressor predicting `y_velocity_ord` normalized to 0-100%)
  3. 4-cluster KMeans Behavioral Archetypes + `archetype_clf` (XGBClassifier)
with `shap.TreeExplainer` attached to every model for plain-English diagnostics.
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
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from backend import config as C
from backend.survey_schema import compute_human_constructs

TECH_PRIOR_FEATURES = [
    "tech_prior_r_ai",
    "tech_prior_code_yield",
    "tech_prior_followup_prob",
    "tech_prior_prompt_complexity",
    "tech_prior_merge_gate_prob",
    "tech_prior_net_churn_ratio",
    "tech_prior_review_load",
    "tech_prior_review_bottleneck",
]

HUMAN_CONSTRUCT_FEATURES = [
    "hum_genai_freq",
    "hum_prompt_detail",
    "hum_verify_effort",
    "hum_vroom_E",
    "hum_vroom_I",
    "hum_vroom_V",
    "hum_vroom_M",
    "hum_mlq_transformational",
    "hum_mlq_passive",
    "hum_span_of_control",
    "hum_span_lead_ratio",
    "hum_team_size",
    "hum_is_lead_reviewer",
]

FUSED_FEATURES = TECH_PRIOR_FEATURES + HUMAN_CONSTRUCT_FEATURES

# Plain-English labels (never expose raw column identifiers to end users)
PLAIN_FEATURE_LABELS = {
    "hum_verify_effort": "Line-by-line AI code verification rigor",
    "hum_genai_freq": "Daily reliance on generative AI code",
    "hum_prompt_detail": "Detailed prompt constraints & edge cases",
    "hum_vroom_E": "Confidence in spotting hidden AI bugs (Expectancy)",
    "hum_vroom_I": "Whether verification is rewarded over raw speed (Instrumentality)",
    "hum_vroom_V": "Personal commitment to clean, bug-free code (Valence)",
    "hum_vroom_M": "Overall verification motivation (Expectancy x Instrumentality x Valence)",
    "hum_mlq_transformational": "Active technical leadership & code scrutiny",
    "hum_mlq_passive": "Early leadership involvement before failures occur",
    "hum_span_of_control": "Reviewer workload & PR queue bottlenecks",
    "hum_span_lead_ratio": "Single reviewer covering 3+ developers",
    "hum_team_size": "Active team size",
    "hum_is_lead_reviewer": "Lead architect / code reviewer perspective",
    "tech_prior_r_ai": "Matched public AI-code volume ratio",
    "tech_prior_code_yield": "Matched AI answer code volume",
    "tech_prior_followup_prob": "Matched prompt ambiguity / follow-up likelihood",
    "tech_prior_prompt_complexity": "Matched prompt specification depth",
    "tech_prior_merge_gate_prob": "Matched PR merge-gate screening rate",
    "tech_prior_net_churn_ratio": "Matched code addition vs. refactoring churn balance",
    "tech_prior_review_load": "Matched repository review intensity",
    "tech_prior_review_bottleneck": "Matched reviewer bottleneck pressure",
}

REWORK_BANDS = ["< 10%", "10% - 25%", "26% - 50%", "> 50%"]


def load_public_priors(priors_path: Path = C.PUBLIC_PRIORS_PATH) -> dict[str, Any]:
    p = Path(priors_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Public priors file not found: {p}. Run `python backend/1_train_public_devgpt.py` first."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def align_survey_to_priors(df: pd.DataFrame, priors: dict[str, Any]) -> pd.DataFrame:
    """Map anonymous cohort features or raw S1-S4 rows to matched Stage-1 DevGPT priors."""
    if all(col in df.columns for col in HUMAN_CONSTRUCT_FEATURES):
        hum_df = df.copy()
    else:
        hum_df = compute_human_constructs(df)

    bounds = priors["dimension_bounds"]

    # Normalized alignment axes in [0, 1] directly from standardized hum_* constructs
    t_freq = np.clip((hum_df["hum_genai_freq"].astype(float).fillna(0.6) * 5.0 - 1.0) / 4.0, 0.0, 1.0)
    t_detail = np.clip((hum_df["hum_prompt_detail"].astype(float).fillna(0.6) * 5.0 - 1.0) / 4.0, 0.0, 1.0)
    t_verify = np.clip(hum_df["hum_verify_effort"].astype(float).fillna(0.5), 0.0, 1.0)
    # Exact equal-weighted construct mean hum_span_of_control (zero arbitrary weights)
    t_span = np.clip(hum_df["hum_span_of_control"].astype(float).fillna(0.5), 0.0, 1.0)

    def _lerp(low_val: float, high_val: float, t: pd.Series | np.ndarray) -> np.ndarray:
        return np.asarray(low_val + (high_val - low_val) * np.asarray(t, dtype=float), dtype=float)

    hum_df["tech_prior_r_ai"] = _lerp(bounds["r_ai_q25"], bounds["r_ai_q75"], t_freq)
    hum_df["tech_prior_code_yield"] = _lerp(bounds["code_yield_q25"], bounds["code_yield_q75"], t_freq)
    hum_df["tech_prior_followup_prob"] = _lerp(bounds["followup_prob_low_detail"], bounds["followup_prob_high_detail"], t_detail)
    hum_df["tech_prior_prompt_complexity"] = _lerp(bounds["prompt_complexity_q25"], bounds["prompt_complexity_q75"], t_detail)
    hum_df["tech_prior_merge_gate_prob"] = _lerp(bounds["merge_prob_low_verify"], bounds["merge_prob_high_verify"], t_verify)
    hum_df["tech_prior_net_churn_ratio"] = _lerp(bounds["net_churn_q75"], bounds["net_churn_q25"], t_verify)
    hum_df["tech_prior_review_load"] = _lerp(bounds["review_load_q25"], bounds["review_load_q75"], t_span)
    hum_df["tech_prior_review_bottleneck"] = _lerp(bounds["review_participants_q25"], bounds["review_participants_q75"], t_span)
    return hum_df


def load_cohort_dataset(
    survey_features_path: Path = C.SURVEY_FEATURES_PATH,
    validated_csv_path: Path = C.VALIDATED_COHORT_CSV,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the 154-row real survey_features.parquet and append any live validated CSV rows."""
    sf_path = Path(survey_features_path)
    if not sf_path.exists():
        raise FileNotFoundError(
            f"Processed survey cohort not found at {sf_path}. "
            "Run `python scripts/process_survey.py --csv responses.csv` first."
        )

    base_df = pd.read_parquet(sf_path)
    # Guard strictly against any leaked PII/handle/repo columns
    forbidden = [c for c in base_df.columns if any(k in c.lower() for k in ("id_gh", "id_repo", "unnamed", "email"))]
    if forbidden:
        raise ValueError(f"Forbidden PII columns detected in {sf_path}: {forbidden}")

    n_base = int(len(base_df))
    n_live = 0
    combined = base_df.copy()

    csv_path = Path(validated_csv_path)
    if csv_path.exists():
        live_raw = pd.read_csv(csv_path)
        req = {"OUTCOME_BUGS", "OUTCOME_VELOCITY", "GENAI_VERIFY_TIME", "GENAI_PASTE_RAW"}
        if req.issubset(live_raw.columns):
            live_raw = live_raw.dropna(subset=["OUTCOME_BUGS", "OUTCOME_VELOCITY"]).reset_index(drop=True)
            if len(live_raw) > 0:
                live_feats = compute_human_constructs(live_raw)
                live_feats = live_feats.dropna(subset=["y_defect", "y_velocity_ord"]).reset_index(drop=True)
                n_live = int(len(live_feats))
                if n_live > 0:
                    combined = pd.concat([combined, live_feats], ignore_index=True)

    meta = {
        "n_survey_base": n_base,
        "n_live_appended": n_live,
        "n_total": int(len(combined)),
        "n_teams": int(combined["team_code"].nunique()),
        "data_source": "survey_features+live_csv" if n_live > 0 else "survey_features_154",
    }
    return combined, meta


def make_xgb_models(pos_weight: float = 1.0) -> tuple[xgb.XGBClassifier, xgb.XGBRegressor]:
    common = dict(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=2.0,
        n_jobs=-1,
        tree_method="hist",
        random_state=C.SEED,
    )
    cdrs_model = xgb.XGBClassifier(**common, scale_pos_weight=pos_weight, eval_metric="logloss")
    pvi_model = xgb.XGBRegressor(**common)
    return cdrs_model, pvi_model


def _auto_label_archetypes(centroids_z: np.ndarray, feat_names: list[str]) -> dict[int, dict[str, str]]:
    """Deterministically assign plain-English archetype labels via optimal centroid-trait matching."""
    idx = {f: i for i, f in enumerate(feat_names)}
    archetype_specs = [
        {
            "name": "Disciplined AI-Augmented",
            "summary": "High AI reliance paired with detailed prompts, high verification rigor, and strong motivation.",
            "weights": {
                "hum_verify_effort": +1.2,
                "hum_prompt_detail": +1.2,
                "hum_vroom_M": +1.3,
                "hum_genai_freq": +0.8,
            },
        },
        {
            "name": "Unverified Copy-Pasters",
            "summary": "Lowest line-by-line verification effort combined with heavy single-reviewer bottlenecks.",
            "weights": {
                "hum_verify_effort": -1.4,
                "hum_prompt_detail": -1.0,
                "hum_vroom_M": -1.0,
                "hum_span_of_control": +1.1,
            },
        },
        {
            "name": "Cautious Manual Builders",
            "summary": "Strong transformational oversight, distributed code reviews, and thorough verification.",
            "weights": {
                "hum_mlq_transformational": +1.4,
                "hum_mlq_passive": +1.2,
                "hum_vroom_I": +1.0,
                "hum_span_of_control": -1.0,
            },
        },
        {
            "name": "Under-Guided Autonomous Teams",
            "summary": "Low transformational leadership and low verification incentives with uncoordinated oversight.",
            "weights": {
                "hum_mlq_transformational": -1.4,
                "hum_mlq_passive": -1.2,
                "hum_vroom_I": -1.1,
                "hum_span_lead_ratio": -0.6,
            },
        },
    ]

    n_clusters = centroids_z.shape[0]
    score_mat = np.zeros((n_clusters, len(archetype_specs)), dtype=float)
    for c_i in range(n_clusters):
        for a_j, spec in enumerate(archetype_specs):
            score_mat[c_i, a_j] = sum(
                w * centroids_z[c_i, idx[f]] for f, w in spec["weights"].items() if f in idx
            )

    row_ind, col_ind = linear_sum_assignment(-score_mat)
    return {
        int(r): {"label": archetype_specs[c]["name"], "summary": archetype_specs[c]["summary"]}
        for r, c in zip(row_ind, col_ind)
    }


def _fit_behavioral_archetypes(fused: pd.DataFrame) -> dict[str, Any]:
    """Fit 4-cluster KMeans on standardized hum_* constructs + XGBoost/TreeSHAP classifier."""
    X_hum = fused[HUMAN_CONSTRUCT_FEATURES].astype(float)
    scaler = StandardScaler()
    X_z = scaler.fit_transform(X_hum)

    kmeans = KMeans(n_clusters=4, n_init=20, random_state=C.SEED)
    cluster_ids = kmeans.fit_predict(X_z)
    label_map = _auto_label_archetypes(kmeans.cluster_centers_, HUMAN_CONSTRUCT_FEATURES)

    clf = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        n_jobs=-1,
        tree_method="hist",
        random_state=C.SEED,
        eval_metric="mlogloss",
    )
    clf.fit(X_hum, cluster_ids)
    explainer = shap.TreeExplainer(clf)

    tmp = fused.copy()
    tmp["cluster_id"] = cluster_ids
    total_n = max(len(tmp), 1)
    profiles = []
    for cid in sorted(label_map):
        sub = tmp[tmp["cluster_id"] == cid]
        n_c = int(len(sub))
        profiles.append({
            "cluster_id": int(cid),
            "label": label_map[cid]["label"],
            "summary": label_map[cid]["summary"],
            "n": n_c,
            "cohort_pct": round(100.0 * n_c / total_n, 1),
            "defect_rate": round(float(sub["y_defect"].mean()), 4),
            "mean_rework_ord": round(float(sub["y_rework_ord"].mean()), 3) if "y_rework_ord" in sub else 0.0,
            "mean_velocity_ord": round(float(sub["y_velocity_ord"].mean()), 3),
            "mean_verify_effort": round(float(sub["hum_verify_effort"].mean()), 3),
            "mean_prompt_detail": round(float(sub["hum_prompt_detail"].mean()), 3),
            "mean_vroom_M": round(float(sub["hum_vroom_M"].mean()), 3),
            "mean_mlq_transformational": round(float(sub["hum_mlq_transformational"].mean()), 3),
            "mean_span_of_control": round(float(sub["hum_span_of_control"].mean()), 3),
            "mean_genai_freq": round(float(sub["hum_genai_freq"].mean()), 3),
        })

    return {
        "scaler": scaler,
        "kmeans": kmeans,
        "classifier": clf,
        "explainer": explainer,
        "features": HUMAN_CONSTRUCT_FEATURES,
        "label_map": label_map,
        "profiles": profiles,
    }


def train_stage2_models(
    priors_path: Path = C.PUBLIC_PRIORS_PATH,
    survey_features_path: Path = C.SURVEY_FEATURES_PATH,
    validated_csv: Path = C.VALIDATED_COHORT_CSV,
    out_path: Path = C.STAGE2_MODELS_PATH,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Stage-2 XGBoost CDRS, PVI, and 4-Archetype models on real cohort responses."""
    priors = load_public_priors(priors_path)
    cohort_df, meta = load_cohort_dataset(survey_features_path, validated_csv)

    fused = align_survey_to_priors(cohort_df, priors)
    fused = fused.dropna(subset=["y_defect", "y_velocity_ord"]).reset_index(drop=True)

    X = fused[FUSED_FEATURES].astype(float)
    y_def = fused["y_defect"].astype(int).values
    y_vel = fused["y_velocity_ord"].astype(float).values

    pos = max(float(np.sum(y_def == 1)), 1.0)
    pw = float(np.sum(y_def == 0)) / pos

    cdrs_model, pvi_model = make_xgb_models(pos_weight=pw)
    cdrs_model.fit(X, y_def)
    pvi_model.fit(X, y_vel)

    cdrs_explainer = shap.TreeExplainer(cdrs_model)
    pvi_explainer = shap.TreeExplainer(pvi_model)

    cdrs_shap = np.asarray(cdrs_explainer.shap_values(X))
    if cdrs_shap.ndim == 3:
        cdrs_shap = cdrs_shap[:, :, 1]

    global_imp = (
        pd.DataFrame({
            "feature": FUSED_FEATURES,
            "label": [PLAIN_FEATURE_LABELS.get(f, f) for f in FUSED_FEATURES],
            "mean_abs_shap": np.abs(cdrs_shap).mean(axis=0),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    archetypes = _fit_behavioral_archetypes(fused)

    bundle = {
        "mode": meta["data_source"],
        "n_survey_base": meta["n_survey_base"],
        "n_live_appended": meta["n_live_appended"],
        "n_rows": int(len(fused)),
        "n_teams": int(fused["team_code"].nunique()),
        "features": FUSED_FEATURES,
        "cdrs_model": cdrs_model,
        "pvi_model": pvi_model,
        "cdrs_explainer": cdrs_explainer,
        "pvi_explainer": pvi_explainer,
        "archetypes": archetypes,
        "global_importance": global_imp,
        "training_summary": {
            "defect_rate": float(np.mean(y_def)),
            "mean_velocity": float(np.mean(y_vel)),
            "in_sample_cdrs": cdrs_model.predict_proba(X)[:, 1].tolist(),
            "actual_bugs_ord": fused["y_bugs_ord"].tolist() if "y_bugs_ord" in fused else y_def.tolist(),
            "actual_rework_ord": fused["y_rework_ord"].tolist() if "y_rework_ord" in fused else [],
        },
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    if verbose:
        print(
            f"[Stage 2] Trained XGBoost+SHAP ({meta['data_source']}, "
            f"n={len(fused)} [base={meta['n_survey_base']}, live={meta['n_live_appended']}], "
            f"teams={fused['team_code'].nunique()}) -> {out_path}"
        )
    return bundle


def load_stage2_bundle(
    model_path: Path = C.STAGE2_MODELS_PATH,
    priors_path: Path = C.PUBLIC_PRIORS_PATH,
    survey_features_path: Path = C.SURVEY_FEATURES_PATH,
    validated_csv: Path = C.VALIDATED_COHORT_CSV,
) -> dict[str, Any]:
    p = Path(model_path)
    if p.exists():
        bundle = joblib.load(p)
        if "archetypes" in bundle and "hum_mlq_passive" in bundle.get("features", []):
            return bundle
    return train_stage2_models(
        priors_path=priors_path,
        survey_features_path=survey_features_path,
        validated_csv=validated_csv,
        out_path=p,
        verbose=False,
    )


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _predict_archetype_with_shap(fused_row: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, Any]:
    arch = bundle["archetypes"]
    X_hum = fused_row[arch["features"]].astype(float)
    probs = arch["classifier"].predict_proba(X_hum)[0]
    cid = int(np.argmax(probs))
    prob = float(probs[cid])

    sv = np.asarray(arch["explainer"].shap_values(X_hum))
    # For multiclass TreeExplainer: shape (n, features, n_classes) or list of arrays
    if isinstance(sv, list):
        sv_c = np.asarray(sv[cid])[0]
    elif sv.ndim == 3:
        sv_c = sv[0, :, cid]
    else:
        sv_c = sv[0]

    ranked = sorted(
        zip(arch["features"], sv_c.tolist()),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:3]
    top_drivers = [
        f"{PLAIN_FEATURE_LABELS.get(f, f)} ({'supports' if s > 0 else 'offsets'} match, SHAP {s:+.2f})"
        for f, s in ranked
    ]

    profile = next(p for p in arch["profiles"] if p["cluster_id"] == cid)
    rework_idx = int(np.clip(round(profile["mean_rework_ord"]), 0, 3))
    return {
        "cluster_id": cid,
        "label": profile["label"],
        "summary": profile["summary"],
        "match_prob": prob,
        "cohort_n": profile["n"],
        "cohort_pct": profile["cohort_pct"],
        "defect_rate": profile["defect_rate"],
        "mean_rework_ord": profile["mean_rework_ord"],
        "typical_rework_band": REWORK_BANDS[rework_idx],
        "mean_velocity_ord": profile["mean_velocity_ord"],
        "top_drivers": top_drivers,
    }


def predict_with_shap(
    survey_row: dict[str, Any] | pd.DataFrame,
    bundle: dict[str, Any],
    priors: dict[str, Any],
) -> dict[str, Any]:
    """Run Stage-2 XGBoost + TreeExplainer SHAP inference on one anonymous survey submission."""
    df_in = pd.DataFrame([survey_row]) if isinstance(survey_row, dict) else survey_row.iloc[[0]].copy()
    fused = align_survey_to_priors(df_in, priors)
    feats = bundle["features"]
    X = fused[feats].astype(float)

    cdrs_model = bundle["cdrs_model"]
    pvi_model = bundle["pvi_model"]
    cdrs_exp = bundle["cdrs_explainer"]
    pvi_exp = bundle["pvi_explainer"]

    cdrs_prob = float(cdrs_model.predict_proba(X)[0, 1])
    pvi_raw = float(np.clip(pvi_model.predict(X)[0], 0.0, 3.0))
    pvi_pct = float(np.clip(pvi_raw / 3.0, 0.0, 1.0) * 100.0)

    sv_cdrs = np.asarray(cdrs_exp.shap_values(X))
    if sv_cdrs.ndim == 3:
        sv_cdrs = sv_cdrs[0, :, 1]
    else:
        sv_cdrs = sv_cdrs[0]

    sv_pvi = np.asarray(pvi_exp.shap_values(X))[0]

    base_ev = cdrs_exp.expected_value
    if isinstance(base_ev, (list, np.ndarray)):
        base_ev = float(np.asarray(base_ev).ravel()[-1])
    else:
        base_ev = float(base_ev)

    total_logit = base_ev + float(np.sum(sv_cdrs))
    base_prob = _sigmoid(base_ev)
    pp_contrib = {}
    for feat, s_val in zip(feats, sv_cdrs):
        prob_without = _sigmoid(total_logit - float(s_val))
        pp_contrib[feat] = float((cdrs_prob - prob_without) * 100.0)

    feat_vals = {f: float(X[f].iloc[0]) for f in feats}
    shap_dict = {f: float(s) for f, s in zip(feats, sv_cdrs)}
    pvi_shap_dict = {f: float(s) for f, s in zip(feats, sv_pvi)}

    narrative = explain_shap_in_plain_english(shap_dict, feat_vals, pp_contrib=pp_contrib, cdrs_prob=cdrs_prob)
    archetype_match = _predict_archetype_with_shap(fused, bundle)

    return {
        "cdrs_prob": cdrs_prob,
        "cdrs_pct": cdrs_prob * 100.0,
        "pvi_raw": pvi_raw,
        "pvi_pct": pvi_pct,
        "v_score": float(fused["hum_verify_effort"].iloc[0]),
        "vroom_E": float(fused["hum_vroom_E"].iloc[0]),
        "vroom_I": float(fused["hum_vroom_I"].iloc[0]),
        "vroom_V": float(fused["hum_vroom_V"].iloc[0]),
        "vroom_M": float(fused["hum_vroom_M"].iloc[0]),
        "base_prob": base_prob,
        "cdrs_shap": shap_dict,
        "cdrs_pp_contrib": pp_contrib,
        "pvi_shap": pvi_shap_dict,
        "feature_values": feat_vals,
        "narrative": narrative,
        "archetype": archetype_match,
        "model_mode": bundle.get("mode", "unknown"),
    }


def _action_for_feature(feature: str, pushes_risk_up: bool, val: float) -> tuple[str, str, str]:
    """Return (what_is_happening, why_it_creates_risk, managerial_action) in plain English."""
    if feature == "hum_verify_effort":
        if pushes_risk_up:
            return (
                f"Skipping thorough line-by-line inspection of AI code (verification rigor is {val:.0%})",
                "AI-generated code frequently compiles cleanly while hiding subtle edge-case bugs or silent logic errors that pass quick visual checks.",
                "Require a brief verification checklist on every AI-assisted pull request: edge-case unit tests plus a manual line-by-line diff review before merge.",
            )
        return (
            f"Strong hands-on verification effort ({val:.0%})",
            "Spending more time inspecting and testing AI output than generating it catches hallucinations before they reach the main branch.",
            "Keep protecting dedicated verification time in sprint estimates so developers are not pressured to paste unreviewed AI snippets.",
        )

    if feature == "hum_vroom_I":
        if pushes_risk_up:
            return (
                f"Low belief that careful verification is rewarded ({val * 5:.1f}/5)",
                "Under Vroom's expectancy theory, when teams reward shipping fast more than verifying carefully, developers rationally skip deep inspection.",
                "Update code-review grading and team recognition so catching edge-case bugs and rejecting sloppy AI boilerplate is explicitly rewarded.",
            )
        return (
            f"Clear incentives rewarding verification quality ({val * 5:.1f}/5)",
            "When team evaluations reward defect-free code over raw commit volume, developers invest effort in catching subtle AI mistakes.",
            "Continue recognizing thorough reviewers and making quality gates part of milestone evaluations.",
        )

    if feature == "hum_vroom_E":
        if pushes_risk_up:
            return (
                f"Lower confidence in spotting subtle AI flaws ({val * 5:.1f}/5)",
                "If developers feel unsure how to test unfamiliar AI-generated syntax or edge cases, hidden logic errors slip through unchallenged.",
                "Pair developers on complex AI-generated modules and require explicit boundary/edge-case test prompts before accepting generated code.",
            )
        return (
            f"High technical confidence in auditing AI code ({val * 5:.1f}/5)",
            "Strong testing and debugging confidence lets developers challenge questionable AI assumptions rather than trusting them blindly.",
            "Encourage senior team members to share edge-case testing templates across the team.",
        )

    if feature == "hum_vroom_V":
        if pushes_risk_up:
            return (
                f"Weaker personal priority placed on code maintainability ({val * 5:.1f}/5)",
                "Treating AI code as 'good enough if it runs' allows technical debt and brittle abstractions to accumulate rapidly.",
                "Hold short architecture walkthroughs during milestone reviews so team members take shared ownership of long-term code cleanliness.",
            )
        return (
            f"Strong personal pride in clean, maintainable code ({val * 5:.1f}/5)",
            "High intrinsic quality standards act as an internal safeguard against shipping messy AI boilerplate.",
            "Maintain peer design reviews to reinforce shared craftsmanship standards.",
        )

    if feature == "hum_vroom_M":
        if pushes_risk_up:
            return (
                f"Low overall verification motivation score ({val:.2f} out of 1.00)",
                "Because motivation is multiplicative (Expectancy x Instrumentality x Valence), a drop in any single pillar weakens verification effort.",
                "Address the lowest pillar among skill confidence, quality incentives, and code craftsmanship rather than only adding more rules.",
            )
        return (
            f"Healthy overall verification motivation ({val:.2f} out of 1.00)",
            "Balanced confidence, incentives, and quality pride sustain consistent manual checks on AI code.",
            "Keep workload realistic so time pressure does not erode this motivation near deadlines.",
        )

    if feature in ("hum_span_of_control", "hum_span_lead_ratio", "tech_prior_review_load", "tech_prior_review_bottleneck"):
        if pushes_risk_up:
            return (
                "Reviewer overload and pull-request queue bottlenecks",
                "When one reviewer covers too many developers or diffs sit for 24-48+ hours, reviewers experience fatigue and rubber-stamp large AI diffs.",
                "Cap single-reviewer load below 3 developers, rotate peer reviewers, and split large AI-assisted PRs into smaller reviewable commits.",
            )
        return (
            "Manageable code-review load and turnaround",
            "Balanced review distribution prevents reviewer fatigue and ensures AI-generated diffs actually get read carefully.",
            "Preserve smaller PR batch sizes and distributed review ownership as the milestone progresses.",
        )

    if feature in ("hum_mlq_transformational", "hum_mlq_passive"):
        if pushes_risk_up:
            return (
                "Passive or hands-off technical leadership during coding",
                "When leads only step in after production breaks, unverified AI assumptions accumulate unnoticed until late integration.",
                "Shift leads from after-the-fact firefighting to proactive mid-sprint PR walkthroughs that question AI logic early.",
            )
        return (
            "Active, coaching-oriented technical leadership",
            "Leaders who encourage critical questioning and enforce test standards catch AI hallucinations early in the workflow.",
            "Keep running brief technical check-ins focused on testing edge cases and architectural fit.",
        )

    if feature in ("hum_genai_freq", "tech_prior_r_ai", "tech_prior_code_yield"):
        if pushes_risk_up:
            return (
                f"Heavy daily AI code volume (matched public AI-code ratio ~{val:.2f})" if "tech_prior" in feature else "Heavy daily reliance on generative AI code",
                "Public GitHub data shows merged PRs often carry high AI code volume without failing the merge gate, pushing defect risk downstream unless manually verified.",
                "Pair high AI code generation speed with mandatory automated tests and peer inspection on every AI-generated block.",
            )
        return (
            "Moderate, controlled AI code volume",
            "Keeping AI-generated chunks smaller makes each pull request easier for humans to audit line by line.",
            "Continue keeping AI-assisted changes scoped to small, testable units.",
        )

    if feature in ("hum_prompt_detail", "tech_prior_followup_prob", "tech_prior_prompt_complexity"):
        if pushes_risk_up:
            return (
                "Short or under-specified AI prompts",
                "Vague prompts force AI tools to guess edge cases, error handling, and interfaces, increasing silent assumption mismatches.",
                "Include explicit constraints, error-handling rules, and expected edge cases directly inside prompts before generating code.",
            )
        return (
            "Detailed, constraint-driven prompting habits",
            "Specifying edge cases and rules upfront narrows AI ambiguity and produces cleaner, easier-to-verify implementations.",
            "Share effective team prompt templates that require edge-case handling and unit tests.",
        )

    nice_label = PLAIN_FEATURE_LABELS.get(feature, "Workflow factor")
    if pushes_risk_up:
        return (
            f"{nice_label} is elevating risk",
            "This pattern aligns with higher defect likelihood in our calibrated socio-technical model.",
            "Review this workflow dimension with your team during your next retrospective.",
        )
    return (
        f"{nice_label} is helping lower risk",
        "This pattern aligns with stronger verification and cleaner delivery outcomes.",
        "Maintain this practice across upcoming milestones.",
    )


def explain_shap_in_plain_english(
    shap_dict: dict[str, float],
    feature_values: dict[str, float],
    pp_contrib: dict[str, float] | None = None,
    cdrs_prob: float | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Translate raw SHAP contributions into clear, jargon-free managerial diagnostic items."""
    ranked = sorted(shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)
    items: list[dict[str, Any]] = []
    for feat, s_val in ranked:
        if abs(s_val) < 1e-4 and len(items) >= 3:
            continue
        val = float(feature_values.get(feat, 0.0))
        pushes_up = s_val > 0
        pp = pp_contrib.get(feat, 0.0) if pp_contrib else 0.0
        what, why, action = _action_for_feature(feat, pushes_up, val)
        direction_word = "increased" if pushes_up else "reduced"
        if abs(pp) >= 0.5:
            headline = f"{what} {direction_word} your predicted bug risk by {pp:+.1f} percentage points."
        else:
            headline = f"{what} {'pushed' if pushes_up else 'pulled'} your predicted bug risk {'up' if pushes_up else 'down'} slightly ({pp:+.1f} percentage points)."
        items.append({
            "feature": feat,
            "label": PLAIN_FEATURE_LABELS.get(feat, "Workflow factor"),
            "direction": "risk_up" if pushes_up else "risk_down",
            "shap_log_odds": float(s_val),
            "pp_impact": float(pp),
            "headline": headline,
            "what": what,
            "why": why,
            "action": action,
        })
        if len(items) >= top_k:
            break
    return items


if __name__ == "__main__":
    train_stage2_models()
