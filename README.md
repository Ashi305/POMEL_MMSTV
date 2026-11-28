# MMSTV — Anonymous Socio-Technical AI Verification & Risk Diagnostics

**MMSTV** helps software teams and researchers understand how generative AI reliance, verification habits, motivation, leadership, and review workload combine to affect **milestone velocity** and **post-merge bug risk**.

- **100% Anonymous:** Never collects names, emails, GitHub usernames, or repository URLs. Teams can optionally enter a self-chosen passphrase (e.g., `BlueMango42`) solely for anonymous team-level grouping.
- **Zero Invented Formulas:** All preprocessing uses cited literature equations (Xiao et al. 2024; Nagappan & Ball 2005; Forsgren et al. 2018; Vroom 1964; Cronbach 1951). All risk (`CDRS`) and velocity (`PVI`) scores are learned by **XGBoost + Tree SHAP** models.
- **Plain-English Diagnostics & Report Charts:** Generates plain-English managerial action plans, live Section S5 validation logging, and 300 DPI PNG figures ready for papers and project reports.

---

## Quick Start

### 1. Set up the Python environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On macOS/Linux, activate with `source .venv/bin/activate`.)*

### 2. Run the full pipeline & automated tests

```powershell
python run_all.py
```

This runs:
1. `backend/1_train_public_devgpt.py` — Trains Stage-1 XGBoost models on real post-Nov 30, 2022 `DevGPT + GHArchive` data and extracts empirical behavioral priors.
2. `backend/2_fuse_and_train_cohort.py` — Aligns survey profiles to Stage-1 priors and trains the Stage-2 `CDRS` and `PVI` XGBoost + Tree SHAP models.
3. `backend/3_evaluate_and_validate.py` — Runs Cronbach's alpha reliability checks and 5-fold `GroupKFold` ablation (`Technical-Only` vs. `Human-Only` vs. `Fused MMSTV`).
4. `pytest tests/test_end_to_end.py -v` — Verifies anonymity, formulas, SHAP explanations, CSV logging/retraining, and 300 DPI PNG exports in an isolated temporary directory.

### 3. Launch the Streamlit Dashboard

```powershell
streamlit run frontend/5_app_frontend.py
```

Inside the web app:
- **Tab 1 (Assessment & Diagnostic Report):** Complete Sections S1–S4 to get your **PVI %**, **CDRS %**, downloadable 300 DPI SHAP chart, and plain-English managerial recommendations.
- **Tab 2 (Reality-Check Validation):** Submit actual milestone outcomes (Section S5) and rate diagnostic accuracy. Records save to `data/validated_cohort_responses.csv`; once **15+ records** are collected, click **"Retrain XGBoost Models on Live Cohort Data"** in the sidebar.
- **Tab 3 (Report-Ready Charts):** View and download all four 300 DPI `.png` figures for your IEEE paper or report.
- **Tab 4 (Automated Test Suite):** Run `pytest` directly from the browser.

---

## Google Form Deployment (Optional Cohort Collection)

To generate an identical 100% anonymous Google Form:

```powershell
python scripts/generate_google_form.py
```

This writes `survey/create_google_form.gs` (paste into Google Apps Script and run `createMmstvForm()`) and `survey/questionnaire.md`.
