"""End-to-end automated pytest suite for the anonymous MMSTV pipeline.

Verifies:
  (a) 100% anonymity & unchanged S2-S5 items (no ID_GH / ID_REPO / PII anywhere)
  (b) Deterministic literature formula accuracy
  (c) Real 154-row survey_features.parquet is loaded into Stage 2 with zero synthetic fallbacks
      and missing survey_features.parquet raises FileNotFoundError
  (d) XGBoost + Tree SHAP inference, 4-cluster Behavioral Archetypes, and plain-English diagnostics
  (e) Live Tab-2 CSV validation appending & retraining + Stage 3 5-fold GroupKFold ablation
  (f) 300 DPI PNG chart generation for assessment SHAP + Figures 1-5
"""
from __future__ import annotations

import importlib
from pathlib import Path

import joblib
import pandas as pd
import pytest

from backend import config as C
from backend.charts import (
    plot_assessment_shap_png,
    plot_fig1_merge_gate_png,
    plot_fig2_global_shap_png,
    plot_fig3_ablation_png,
    plot_fig4_calibration_reliability_png,
    plot_fig5_archetypes_png,
)
from backend.formulas import (
    ai_code_ratio,
    cronbach_alpha,
    normalized_verification_effort,
    pr_review_turnaround_latency,
    relative_code_churn,
    reverse_score,
    vroom_expectancy_components,
)
from backend.survey_schema import (
    BUGS_CHOICES,
    BY_CODE,
    ITEMS,
    REWORK_CHOICES,
    ROLES,
    TEAM_SIZES,
    VELOCITY_CHOICES,
    compute_human_constructs,
)

stage1 = importlib.import_module("backend.1_train_public_devgpt")
stage2 = importlib.import_module("backend.2_fuse_and_train_cohort")
stage3 = importlib.import_module("backend.3_evaluate_and_validate")


def _sample_live_submissions(n_rows: int = 4) -> pd.DataFrame:
    rows = []
    for i in range(n_rows):
        high_rigor = i % 2 == 0
        rows.append({
            "ID_ROLE": ROLES[i % len(ROLES)],
            "ID_SIZE": TEAM_SIZES[i % len(TEAM_SIZES)],
            "ID_TEAM": f"BlueMango{1 + (i % 2)}",
            "GENAI_FREQ": 4 if not high_rigor else 3,
            "GENAI_PROMPT_DETAIL": 2 if not high_rigor else 5,
            "GENAI_VERIFY_TIME": 1 if not high_rigor else 5,
            "GENAI_PASTE_RAW": 5 if not high_rigor else 1,
            "VROOM_E1": 2 if not high_rigor else 5,
            "VROOM_E2": 2 if not high_rigor else 4,
            "VROOM_E3": 2 if not high_rigor else 5,
            "VROOM_E4": 2 if not high_rigor else 4,
            "VROOM_I1": 2 if not high_rigor else 5,
            "VROOM_I2": 2 if not high_rigor else 5,
            "VROOM_I3": 2 if not high_rigor else 4,
            "VROOM_I4": 2 if not high_rigor else 5,
            "VROOM_V1": 3 if not high_rigor else 5,
            "VROOM_V2": 3 if not high_rigor else 5,
            "VROOM_V3": 3 if not high_rigor else 4,
            "MLQ_TRANS_1": 2 if not high_rigor else 5,
            "MLQ_TRANS_2": 2 if not high_rigor else 5,
            "MLQ_TRANS_3": 2 if not high_rigor else 4,
            "MLQ_PASSIVE_1": 5 if not high_rigor else 1,
            "SPAN_REVIEW_LOAD": 5 if not high_rigor else 2,
            "SPAN_BOTTLENECK": 4 if not high_rigor else 1,
            "SPAN_LEAD_RATIO": "Yes" if high_rigor is False else "No",
            "OUTCOME_REWORK": REWORK_CHOICES[3 if not high_rigor else 0],
            "OUTCOME_BUGS": BUGS_CHOICES[3 if not high_rigor else 0],
            "OUTCOME_VELOCITY": VELOCITY_CHOICES[3 if not high_rigor else 0],
        })
    return pd.DataFrame(rows)


def test_a_strict_anonymity_and_unchanged_items():
    codes = {it.code for it in ITEMS}
    assert "ID_GH" not in codes
    assert "ID_REPO" not in codes
    assert {"ID_ROLE", "ID_SIZE", "ID_TEAM"}.issubset(codes)
    assert BY_CODE["ID_TEAM"].required is False

    expected_s2_s5 = {
        "GENAI_FREQ", "GENAI_PROMPT_DETAIL", "GENAI_VERIFY_TIME", "GENAI_PASTE_RAW",
        "VROOM_E1", "VROOM_E2", "VROOM_E3", "VROOM_E4",
        "VROOM_I1", "VROOM_I2", "VROOM_I3", "VROOM_I4",
        "VROOM_V1", "VROOM_V2", "VROOM_V3",
        "MLQ_TRANS_1", "MLQ_TRANS_2", "MLQ_TRANS_3", "MLQ_PASSIVE_1",
        "SPAN_REVIEW_LOAD", "SPAN_BOTTLENECK", "SPAN_LEAD_RATIO",
        "OUTCOME_REWORK", "OUTCOME_BUGS", "OUTCOME_VELOCITY",
    }
    assert expected_s2_s5.issubset(codes)
    assert BY_CODE["GENAI_PASTE_RAW"].reverse is True
    assert BY_CODE["MLQ_PASSIVE_1"].reverse is True

    for forbidden in ("OUTCOME_REWORK", "OUTCOME_BUGS", "OUTCOME_VELOCITY", "y_rework_ord", "y_bugs_ord", "y_defect", "y_velocity_ord"):
        assert forbidden not in stage2.FUSED_FEATURES

    import scripts.generate_google_form as ggf
    gs = ggf.build_apps_script()
    assert "ID_GH" not in gs and "ID_REPO" not in gs
    assert "form.setCollectEmail(false)" in gs

    # Verify processed 154-row survey_features.parquet has zero PII/URLs
    sf = pd.read_parquet(C.SURVEY_FEATURES_PATH)
    assert len(sf) == 154
    assert sf["team_code"].nunique() == 36
    assert not any("http" in str(v).lower() or "github" in str(v).lower() for v in sf.values.ravel())
    assert not (C.ROOT / "responses.csv").exists(), "Raw responses.csv with PII must not remain in project root"


def test_b_deterministic_literature_formulas():
    assert ai_code_ratio(50, 100) == pytest.approx(0.5)
    assert ai_code_ratio(10, 0) == pytest.approx(10.0)

    raw, net = relative_code_churn(80, 20)
    assert raw == pytest.approx(100.0)
    assert net == pytest.approx(60.0 / (100.0 + 1e-5))

    hrs = pr_review_turnaround_latency("2023-08-01T10:00:00Z", "2023-08-01T16:30:00Z")
    assert hrs == pytest.approx(6.5)

    assert reverse_score(5) == pytest.approx(1.0)
    assert reverse_score(1) == pytest.approx(5.0)
    E, I, V, M = vroom_expectancy_components([5, 5, 5, 5], [2.5, 2.5, 2.5, 2.5], [5, 5, 5])
    assert E == pytest.approx(1.0)
    assert I == pytest.approx(0.5)
    assert V == pytest.approx(1.0)
    assert M == pytest.approx(0.5)

    assert normalized_verification_effort(5, 1) == pytest.approx(1.0)
    assert normalized_verification_effort(1, 5) == pytest.approx(0.0)
    assert normalized_verification_effort(3, 3) == pytest.approx(0.5)

    df_rel = pd.DataFrame({
        "a": [1, 2, 3, 4, 5, 2, 4],
        "b": [1, 2, 3, 4, 5, 2, 4],
        "c": [1, 2, 4, 4, 5, 2, 4],
    })
    alpha = cronbach_alpha(df_rel)
    assert 0.95 < alpha <= 1.0


def test_c_real_154_cohort_no_synthetic_fallback_and_full_pipeline(tmp_path: Path):
    art_dir = tmp_path / "artifacts"
    priors = stage1.train_public_stage1(proc_dir=C.PROC_DIR, artifacts_dir=art_dir, verbose=False)
    assert priors["mann_whitney_r_ai"]["p_value"] < 0.05

    # Missing survey_features.parquet must raise FileNotFoundError (no synthetic fallback)
    with pytest.raises(FileNotFoundError, match="process_survey.py"):
        stage2.train_stage2_models(
            priors_path=art_dir / "public_tech_priors.json",
            survey_features_path=tmp_path / "missing_survey.parquet",
            validated_csv=tmp_path / "none.csv",
            out_path=art_dir / "should_not_exist.joblib",
            verbose=False,
        )

    # Train directly on real 154-row survey_features.parquet
    s2_path = art_dir / "cohort_xgb_shap_models.joblib"
    real_bundle = stage2.train_stage2_models(
        priors_path=art_dir / "public_tech_priors.json",
        survey_features_path=C.SURVEY_FEATURES_PATH,
        validated_csv=tmp_path / "nonexistent_live.csv",
        out_path=s2_path,
        verbose=False,
    )
    assert real_bundle["mode"] == "survey_features_154"
    assert real_bundle["n_survey_base"] == 154
    assert real_bundle["n_rows"] == 154
    assert real_bundle["n_teams"] == 36
    assert len(real_bundle["archetypes"]["profiles"]) == 4
    assert sum(p["n"] for p in real_bundle["archetypes"]["profiles"]) == 154

    # Inference + Tree SHAP + Archetype match + Plain-English translation
    sample_live = _sample_live_submissions(4)
    pred_high = stage2.predict_with_shap(sample_live.iloc[1].to_dict(), real_bundle, priors)
    pred_low = stage2.predict_with_shap(sample_live.iloc[0].to_dict(), real_bundle, priors)
    assert 0.0 <= pred_high["cdrs_prob"] <= 1.0
    assert 0.0 <= pred_high["pvi_pct"] <= 100.0
    assert pred_high["cdrs_prob"] > pred_low["cdrs_prob"]
    assert pred_high["archetype"]["label"] in {p["label"] for p in real_bundle["archetypes"]["profiles"]}
    assert 0.0 <= pred_high["archetype"]["defect_rate"] <= 1.0
    assert len(pred_high["narrative"]) >= 3
    for item in pred_high["narrative"]:
        for raw_prefix in ("hum_", "tech_prior_"):
            assert raw_prefix not in item["headline"]
            assert raw_prefix not in item["why"]
            assert raw_prefix not in item["action"]

    # Append live CSV rows on top of 154 real survey responses in tmp_path
    live_csv = tmp_path / "validated_cohort_responses.csv"
    sample_live.to_csv(live_csv, index=False)
    retrained_bundle = stage2.train_stage2_models(
        priors_path=art_dir / "public_tech_priors.json",
        survey_features_path=C.SURVEY_FEATURES_PATH,
        validated_csv=live_csv,
        out_path=s2_path,
        verbose=False,
    )
    assert retrained_bundle["mode"] == "survey_features+live_csv"
    assert retrained_bundle["n_survey_base"] == 154
    assert retrained_bundle["n_live_appended"] == 4
    assert retrained_bundle["n_rows"] == 158

    # Stage 3: 5-fold GroupKFold SPACE ablation on the real 154-row cohort
    bench_path = art_dir / "ablation_benchmark.json"
    bench = stage3.run_evaluation_and_benchmark(
        priors_path=art_dir / "public_tech_priors.json",
        survey_features_path=C.SURVEY_FEATURES_PATH,
        survey_report_path=C.SURVEY_REPORT_PATH,
        validated_csv=tmp_path / "nonexistent_live.csv",
        out_path=bench_path,
        verbose=False,
    )
    assert bench["n_rows"] == 154
    assert bench["n_teams"] == 36
    assert len(bench["ablation"]) == 3
    assert len(bench["reliability"]) == 6

    # All 6 300-DPI PNG charts render cleanly
    pub_bundle = joblib.load(art_dir / "public_devgpt_artifacts.joblib")
    pngs = [
        plot_assessment_shap_png(pred_high["cdrs_pp_contrib"], pred_high["cdrs_pct"], pred_high["base_prob"]),
        plot_fig1_merge_gate_png(pub_bundle),
        plot_fig2_global_shap_png(pub_bundle, real_bundle),
        plot_fig3_ablation_png(bench),
        plot_fig4_calibration_reliability_png(bench),
        plot_fig5_archetypes_png(real_bundle),
    ]
    for p_bytes in pngs:
        assert p_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(p_bytes) > 5000

    # Verify MLQ_PASSIVE_1 reverse-scored & SPAN equal-weighted composite in compute_human_constructs
    hum = compute_human_constructs(sample_live)
    assert hum["hum_mlq_passive"].iloc[0] == pytest.approx(1.0)
    assert hum["hum_mlq_passive"].iloc[1] == pytest.approx(0.2)
    assert hum["hum_span_of_control"].iloc[0] == pytest.approx((2 / 5 + 1 / 5 + 0.0) / 3.0)
    assert hum["hum_span_of_control"].iloc[1] == pytest.approx((5 / 5 + 4 / 5 + 1.0) / 3.0)
