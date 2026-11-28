"""MMSTV Socio-Technical Diagnostic & Validation Dashboard.

Run:
    streamlit run frontend/5_app_frontend.py
"""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config as C  # noqa: E402
from backend.charts import (  # noqa: E402
    plot_assessment_shap_png,
    plot_fig1_merge_gate_png,
    plot_fig2_global_shap_png,
    plot_fig3_ablation_png,
    plot_fig4_calibration_reliability_png,
    plot_fig5_archetypes_png,
)
from backend.survey_schema import (  # noqa: E402
    BUGS_CHOICES,
    BY_CODE,
    LIKERT,
    REWORK_CHOICES,
    ROLES,
    TEAM_SIZES,
    VELOCITY_CHOICES,
    sanitize_team_passphrase,
)

stage1 = importlib.import_module("backend.1_train_public_devgpt")
stage2 = importlib.import_module("backend.2_fuse_and_train_cohort")
stage3 = importlib.import_module("backend.3_evaluate_and_validate")

st.set_page_config(page_title="MMSTV · Socio-Technical AI Verification", layout="wide")
st.markdown(
    """<style>
    .block-container{padding-top:1.8rem;max-width:1240px}
    .anon-box{border-left:4px solid #0F766E;padding:.65rem 1rem;background:#F0FDFA;border-radius:4px;font-size:.92rem;margin-bottom:.8rem}
    .diag-card{border:1px solid #E2E8F0;border-left:4px solid #14213D;padding:.75rem 1rem;border-radius:6px;background:#FFFFFF;margin-bottom:.65rem}
    .risk-up{border-left-color:#B91C1C;background:#FEF2F2}
    .risk-down{border-left-color:#0F766E;background:#F0FDFA}
    </style>""",
    unsafe_allow_html=True,
)


def _ensure_artifacts() -> None:
    if not C.PUBLIC_ARTIFACTS_PATH.exists() or not C.PUBLIC_PRIORS_PATH.exists():
        stage1.train_public_stage1(verbose=False)
    if not C.STAGE2_MODELS_PATH.exists():
        stage2.train_stage2_models(verbose=False)
    if not C.ABLATION_BENCHMARK_PATH.exists():
        stage3.run_evaluation_and_benchmark(verbose=False)


@st.cache_resource(show_spinner=False)
def _load_models():
    import joblib
    _ensure_artifacts()
    pub = joblib.load(C.PUBLIC_ARTIFACTS_PATH)
    priors = stage2.load_public_priors()
    s2 = stage2.load_stage2_bundle()
    return pub, priors, s2


@st.cache_data(show_spinner=False)
def _load_benchmark():
    _ensure_artifacts()
    return json.loads(C.ABLATION_BENCHMARK_PATH.read_text(encoding="utf-8"))


def _load_validated_csv() -> pd.DataFrame:
    if C.VALIDATED_COHORT_CSV.exists():
        return pd.read_csv(C.VALIDATED_COHORT_CSV)
    return pd.DataFrame()


def _likert_radio(code: str) -> int:
    item = BY_CODE[code]
    choice = st.radio(
        f"**{item.code}**: {item.text}",
        options=LIKERT,
        index=2,
        horizontal=True,
        key=f"form_{code}",
    )
    return int(choice.split(" ", 1)[0])


# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.title("MMSTV Diagnostic")
    st.markdown(
        '<div class="anon-box"><strong>100% Anonymous Instrument</strong><br>'
        "Zero names, emails, or GitHub handles/URLs are ever collected or stored. "
        "All predictive outputs come strictly from cited literature equations and trained XGBoost + Tree SHAP models.</div>",
        unsafe_allow_html=True,
    )
    team_pass_raw = st.text_input(
        "Optional Anonymous Team Passphrase (`ID_TEAM`)",
        value="",
        placeholder="e.g., BlueMango42",
        help="Optional random passphrase shared only with teammates for anonymous team-level aggregation.",
    )
    team_pass = sanitize_team_passphrase(team_pass_raw)

    pub_bundle, priors, s2_bundle = _load_models()
    bench = _load_benchmark()
    val_df = _load_validated_csv()
    n_live = len(val_df)

    st.divider()
    n_base = s2_bundle.get("n_survey_base", 154)
    st.metric("Cohort Training Rows", f"{s2_bundle.get('n_rows', n_base)} ({n_base} survey + {n_live} live)")
    st.caption(
        f"**Active Model Mode:** Real Survey Cohort (`{s2_bundle.get('n_teams', 36)}` anonymous teams)"
    )

    if st.button("Retrain XGBoost Models on Live Cohort Data", width="stretch"):
        with st.spinner("Retraining Stage-2 XGBoost + Tree SHAP on 154 survey responses + live CSV..."):
            stage2.train_stage2_models(verbose=False)
            stage3.run_evaluation_and_benchmark(verbose=False)
            st.cache_resource.clear()
            st.cache_data.clear()
        st.success(f"Retrained on {n_base} base survey rows + {n_live} live validation records!")
        st.rerun()

st.title("MMSTV · Socio-Technical AI Verification & Defect Risk Diagnostics")
st.caption(
    "Two-stage XGBoost + Tree SHAP framework grounded in DevGPT + GHArchive empirical priors (Stage 1) "
    "and Vroom Expectancy Theory, MLQ Leadership, and Span-of-Control psychometrics (Stage 2)."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Assessment & Diagnostic Report",
    "2. Reality-Check Validation (S5)",
    "3. Training and Validation Charts",
    "4. Automated Test Suite",
])

# ------------------------------------------------------------------ Tab 1
with tab1:
    st.subheader("Anonymous Workflow Assessment (Sections S1–S4)")
    st.caption("Complete Sections S1–S4 below to generate your calibrated velocity, defect risk, and plain-English SHAP action plan.")

    with st.form("assessment_form"):
        st.markdown("#### S1. Role & Team Size")
        c1, c2 = st.columns(2)
        id_role = c1.selectbox(f"**ID_ROLE**: {BY_CODE['ID_ROLE'].text}", options=ROLES, index=2)
        id_size = c2.selectbox(f"**ID_SIZE**: {BY_CODE['ID_SIZE'].text}", options=TEAM_SIZES, index=2)

        st.markdown("#### S2. Generative AI Behavioural Reliance")
        genai_freq = _likert_radio("GENAI_FREQ")
        genai_prompt_detail = _likert_radio("GENAI_PROMPT_DETAIL")
        genai_verify_time = _likert_radio("GENAI_VERIFY_TIME")
        genai_paste_raw = _likert_radio("GENAI_PASTE_RAW")

        st.markdown("#### S3. Vroom's Expectancy Theory (M = E × I × V)")
        with st.expander("Expectancy, Instrumentality & Valence Items (VROOM_E1..E4, I1..I4, V1..V3)", expanded=True):
            vroom_vals = {}
            for code in [
                "VROOM_E1", "VROOM_E2", "VROOM_E3", "VROOM_E4",
                "VROOM_I1", "VROOM_I2", "VROOM_I3", "VROOM_I4",
                "VROOM_V1", "VROOM_V2", "VROOM_V3",
            ]:
                vroom_vals[code] = _likert_radio(code)

        st.markdown("#### S4. Leadership (MLQ) & Span of Control")
        mlq_trans_1 = _likert_radio("MLQ_TRANS_1")
        mlq_trans_2 = _likert_radio("MLQ_TRANS_2")
        mlq_trans_3 = _likert_radio("MLQ_TRANS_3")
        mlq_passive_1 = _likert_radio("MLQ_PASSIVE_1")
        span_review_load = _likert_radio("SPAN_REVIEW_LOAD")
        span_bottleneck = _likert_radio("SPAN_BOTTLENECK")
        span_lead_ratio = st.radio(
            f"**SPAN_LEAD_RATIO**: {BY_CODE['SPAN_LEAD_RATIO'].text}",
            options=["Yes", "No"],
            index=1,
            horizontal=True,
        )

        submitted = st.form_submit_button("Generate Plain-English SHAP Diagnostic Report", type="primary")

    if submitted:
        survey_row = {
            "ID_ROLE": id_role,
            "ID_SIZE": id_size,
            "ID_TEAM": team_pass,
            "GENAI_FREQ": genai_freq,
            "GENAI_PROMPT_DETAIL": genai_prompt_detail,
            "GENAI_VERIFY_TIME": genai_verify_time,
            "GENAI_PASTE_RAW": genai_paste_raw,
            **vroom_vals,
            "MLQ_TRANS_1": mlq_trans_1,
            "MLQ_TRANS_2": mlq_trans_2,
            "MLQ_TRANS_3": mlq_trans_3,
            "MLQ_PASSIVE_1": mlq_passive_1,
            "SPAN_REVIEW_LOAD": span_review_load,
            "SPAN_BOTTLENECK": span_bottleneck,
            "SPAN_LEAD_RATIO": span_lead_ratio,
        }
        pred = stage2.predict_with_shap(survey_row, s2_bundle, priors)
        st.session_state["last_survey_row"] = survey_row
        st.session_state["last_prediction"] = pred

    if "last_prediction" in st.session_state:
        pred = st.session_state["last_prediction"]
        st.divider()
        st.subheader("Executive Diagnostic Summary")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Calibrated Project Velocity Index (PVI)", f"{pred['pvi_pct']:.1f}%", f"{pred['pvi_raw']:.2f} / 3.00 scale")
        k2.metric("Code Defect Risk Score (CDRS)", f"{pred['cdrs_pct']:.1f}%", "P(>= 3 post-merge bugs)")
        k3.metric("Verification Rigor (v)", f"{pred['v_score']:.0%}", "Normalized [0, 1]")
        k4.metric("Vroom Motivation (M = E × I × V)", f"{pred['vroom_M']:.2f}", f"E={pred['vroom_E']:.2f} · I={pred['vroom_I']:.2f} · V={pred['vroom_V']:.2f}")

        arch = pred.get("archetype")
        if arch:
            st.markdown(
                f"""<div class="anon-box">
                <strong>Matched Human-AI Behavioral Archetype: {arch['label']}</strong> ({arch['match_prob']:.0%} match confidence)<br>
                <span>{arch['summary']}</span><br>
                <span><strong>Real Cohort Evidence ({arch['cohort_pct']:.1f}% of cohort, n={arch['cohort_n']}):</strong>
                {arch['defect_rate']:.1%} reported 3+ post-merge bugs · typical AI code rework band: <strong>{arch['typical_rework_band']}</strong></span><br>
                <span style="color:#334155"><strong>Top SHAP Archetype Drivers:</strong> {"; ".join(arch['top_drivers'])}</span>
                </div>""",
                unsafe_allow_html=True,
            )

        shap_png = plot_assessment_shap_png(pred["cdrs_pp_contrib"], pred["cdrs_pct"], pred["base_prob"])
        st.image(shap_png, caption="SHAP Root-Cause Attribution for Your Team Profile (300 DPI)", width="stretch")
        st.download_button(
            "Download SHAP Diagnostic Chart (PNG, 300 DPI)",
            data=shap_png,
            file_name="mmstv_team_shap_diagnostic.png",
            mime="image/png",
        )

        st.markdown("### Plain-English SHAP Narrative & Action Plan")
        for item in pred["narrative"]:
            cls = "risk-up" if item["direction"] == "risk_up" else "risk-down"
            st.markdown(
                f"""<div class="diag-card {cls}">
                <strong>{item['headline']}</strong><br>
                <span style="color:#334155"><strong>Why this matters:</strong> {item['why']}</span><br>
                <span style="color:#0F172A"><strong>Recommended action:</strong> {item['action']}</span>
                </div>""",
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.subheader("Section S5 — Live Reality-Check Validation")
    st.caption(
        "Record your team's real milestone outcomes (Section S5) and rate how accurately the SHAP report matched your workflow. "
        "Section S5 labels are strictly ground truth (y) and never fed as input features (X)."
    )

    if "last_survey_row" not in st.session_state:
        st.info("Submit an anonymous assessment in **Tab 1** first so your S1–S4 vector and XGBoost predictions can be paired with Section S5.")
    else:
        last_row = st.session_state["last_survey_row"]
        last_pred = st.session_state["last_prediction"]
        st.success(
            f"Ready to validate: Role **{last_row['ID_ROLE']}** · Team Size **{last_row['ID_SIZE']}** · "
            f"Team Passphrase **{last_row['ID_TEAM'] or '(none)'}** · Predicted CDRS **{last_pred['cdrs_pct']:.1f}%** · "
            f"Predicted PVI **{last_pred['pvi_pct']:.1f}%**"
        )

        with st.form("s5_validation_form"):
            out_rework = st.radio(f"**OUTCOME_REWORK**: {BY_CODE['OUTCOME_REWORK'].text}", options=REWORK_CHOICES, horizontal=True)
            out_bugs = st.radio(f"**OUTCOME_BUGS**: {BY_CODE['OUTCOME_BUGS'].text}", options=BUGS_CHOICES, horizontal=True)
            out_velocity = st.radio(f"**OUTCOME_VELOCITY**: {BY_CODE['OUTCOME_VELOCITY'].text}", options=VELOCITY_CHOICES, horizontal=True)
            diag_rating = st.slider(
                "Diagnostic Accuracy Rating — How accurately did this SHAP report reflect your team's real workflow?",
                min_value=1,
                max_value=5,
                value=4,
                help="1 = Not accurate at all, 5 = Extremely accurate",
            )
            save_btn = st.form_submit_button("Save Anonymous Validation Record", type="primary")

        if save_btn:
            top_drivers = "; ".join(f"{it['label']} ({it['pp_impact']:+.1f} pp)" for it in last_pred["narrative"][:3])
            arch_label = last_pred["archetype"]["label"] if last_pred.get("archetype") else ""
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                **last_row,
                "OUTCOME_REWORK": out_rework,
                "OUTCOME_BUGS": out_bugs,
                "OUTCOME_VELOCITY": out_velocity,
                "diagnostic_accuracy_rating": int(diag_rating),
                "pred_cdrs_prob": round(last_pred["cdrs_prob"], 4),
                "pred_cdrs_pct": round(last_pred["cdrs_pct"], 2),
                "pred_pvi_pct": round(last_pred["pvi_pct"], 2),
                "archetype_label": arch_label,
                "v_score": round(last_pred["v_score"], 4),
                "vroom_M": round(last_pred["vroom_M"], 4),
                "shap_top_drivers": top_drivers,
            }
            C.VALIDATED_COHORT_CSV.parent.mkdir(parents=True, exist_ok=True)
            existing = _load_validated_csv()
            updated = pd.concat([existing, pd.DataFrame([record])], ignore_index=True)
            updated.to_csv(C.VALIDATED_COHORT_CSV, index=False)
            st.success(f"Saved anonymous validation record #{len(updated)} to `data/validated_cohort_responses.csv`.")
            st.info("Click **Retrain XGBoost Models on Live Cohort Data** in the sidebar to include this record in the cohort models.")

    val_now = _load_validated_csv()
    if not val_now.empty:
        st.markdown("#### Collected Anonymous Validation Records")
        display_cols = [
            "timestamp_utc", "ID_TEAM", "ID_ROLE", "ID_SIZE",
            "pred_cdrs_pct", "pred_pvi_pct", "OUTCOME_BUGS", "OUTCOME_VELOCITY",
            "diagnostic_accuracy_rating", "shap_top_drivers",
        ]
        present_cols = [c for c in display_cols if c in val_now.columns]
        st.dataframe(val_now[present_cols].tail(20), width="stretch", hide_index=True)

        grouped = val_now[val_now["ID_TEAM"].fillna("").astype(str).str.len() > 0]
        if not grouped.empty:
            st.markdown("#### Anonymous Team Summary (`groupby('ID_TEAM')`)")
            team_tbl = grouped.groupby("ID_TEAM", as_index=False).agg(
                submissions=("ID_TEAM", "size"),
                mean_pred_cdrs_pct=("pred_cdrs_pct", "mean"),
                mean_pred_pvi_pct=("pred_pvi_pct", "mean"),
                mean_accuracy_rating=("diagnostic_accuracy_rating", "mean"),
            ).round(2)
            st.dataframe(team_tbl, width="stretch", hide_index=True)

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.subheader("Training & Validation Figures")
    st.caption("All charts are rendered directly from trained Stage 1 & Stage 2 XGBoost + Tree SHAP artifacts.")

    fig1_png = plot_fig1_merge_gate_png(pub_bundle)
    fig2_png = plot_fig2_global_shap_png(pub_bundle, s2_bundle)
    fig3_png = plot_fig3_ablation_png(bench)
    fig4_png = plot_fig4_calibration_reliability_png(bench)
    fig5_png = plot_fig5_archetypes_png(s2_bundle)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Figure 1 — Public DevGPT Merge Gate Analysis")
        st.image(fig1_png, width="stretch")
        st.download_button("Download Figure 1 (PNG)", fig1_png, "fig1_devgpt_merge_gate.png", "image/png")

        st.markdown("#### Figure 3 — SPACE Ablation Benchmark")
        st.image(fig3_png, width="stretch")
        st.download_button("Download Figure 3 (PNG)", fig3_png, "fig3_ablation_benchmark.png", "image/png")

    with col_b:
        st.markdown("#### Figure 2 — Global XGBoost Mean |SHAP|")
        st.image(fig2_png, width="stretch")
        st.download_button("Download Figure 2 (PNG)", fig2_png, "fig2_global_shap_importance.png", "image/png")

        st.markdown("#### Figure 4 — Reliability & Cohort Calibration")
        st.image(fig4_png, width="stretch")
        st.download_button("Download Figure 4 (PNG)", fig4_png, "fig4_reliability_calibration.png", "image/png")

    st.markdown("#### Figure 5 — Human-AI Behavioral Archetypes (154-Respondent Cohort)")
    st.image(fig5_png, width="stretch")
    st.download_button("Download Figure 5 (PNG, 300 DPI)", fig5_png, "fig5_behavioral_archetypes.png", "image/png")

    st.markdown("#### Cronbach's Alpha Psychometric Consistency (Cronbach, 1951)")
    rel_df = pd.DataFrame(bench.get("reliability", []))
    if not rel_df.empty:
        st.dataframe(rel_df[["scale", "k", "n", "alpha", "reliable_ge_0_70", "scale_mean", "scale_sd"]], width="stretch", hide_index=True)

# ------------------------------------------------------------------ Tab 4
with tab4:
    st.subheader("End-to-End Automated Sanity Checks (`pytest`)")
    st.caption(
        "Verifies: (a) zero PII/GitHub fields stored, (b) deterministic literature formula accuracy, "
        "(c) XGBoost + Tree SHAP inference & plain-English translation, (d) CSV validation logging & retraining, "
        "and (e) 300 DPI PNG chart generation in an isolated temporary directory."
    )
    if st.button("Run Automated End-to-End Test Suite", type="primary"):
        with st.spinner("Executing pytest tests/test_end_to_end.py ..."):
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/test_end_to_end.py", "-v"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
        if proc.returncode == 0:
            st.success("All automated end-to-end tests passed!")
        else:
            st.error(f"Tests exited with code {proc.returncode}")
        st.code((proc.stdout or "") + "\n" + (proc.stderr or ""), language="text")
