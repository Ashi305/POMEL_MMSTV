# A‑Z Workflow Documentation for MMSTV (Excluding Paper‑Building Content)

*This guide walks new and existing contributors through the entire MMSTV pipeline – from environment setup to model training, evaluation, UI interaction, and maintenance – using the **real, fully‑anonymous 154‑respondent survey cohort**. All steps are reproducible on Windows (the primary development OS).*

---

## A. Environment Setup

1. **Clone the repository** (if you haven't already):
   ```
   git clone https://github.com/your-org/MMSTV.git
   cd MMSTV
   ```
2. **Create a Python virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. **Install the project dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
4. **Verify the Python version** (MMSTV requires ≥ 3.12):
   ```powershell
   python --version
   ```
5. **Optional – pre‑commit hooks** (helps keep code style consistent):
   ```powershell
   pip install pre-commit
   pre-commit install
   ```

---

## B. Data Acquisition

| Source | Description | File Location | Notes |
|--------|-------------|---------------|-------|
| **DevGPT priors** | Pre‑computed language‑model embeddings for public GitHub repos. | `data/raw/devgpt_priors.parquet` | Downloaded from Zenodo (see `backend/config.py`). |
| **GH Archive** | Event stream of public GitHub activity. | `data/raw/gharchive/*.jsonl.gz` | Updated monthly via the `scripts/download_gharchive.py` script. |
| **Survey responses** | Anonymous CSV of 154 completed Google Form entries. | `data/raw/survey/responses.csv` *(only needed for first‑time processing)* | After processing, the raw CSV is **deleted** to guarantee anonymity. |
| **Live cohort submissions** | Incremental survey rows collected after deployment. | `data/validated_cohort_responses.csv` | May be empty initially. |

---

## C. Preliminary Data Preparation (Stage 1)

1. **Generate DevGPT priors** (if the repository does not already contain them):
   ```powershell
   python scripts/generate_dev_gpt_priors.py
   ```
2. **Ingest GH Archive events** and produce the *public‑only* feature matrix:
   ```powershell
   python backend/1_collect_and_preprocess_public.py
   ```
   - Output: `data/processed/public_features.parquet` (≈ 30 K rows).
3. **Run basic sanity checks**:
   ```powershell
   python -m pytest tests/test_stage1_public.py -q
   ```

---

## D. Survey Processing & Psychometrics (`mmstv/survey/psychometrics.py` & `scripts/process_survey.py`)

1. **Process the raw survey CSV** (only the first time):
   ```powershell
   python scripts/process_survey.py --csv data/raw/survey/responses.csv
   ```
   - The script:
     * Filters consented rows (`CONSENT` starts with "Yes").
     * Optionally drops straight‑liners (`--keep-straightliners` disables this). 
     * Factorises the hidden `Unnamed: 30` column (repo URL) into anonymous team IDs `team_01 … team_36`.
     * Removes `Unnamed: 29` (user handles) and the original URL column.
     * Computes all **human‑centric constructs** (`hum_*`) defined in the specification.
     * Generates a reliability report (`survey_report.json`) containing Cronbach's α and Harman's single‑factor test.
   - Output: `data/processed/survey_features.parquet` (154 rows, no PII).
2. **Verify the output**:
   ```powershell
   python -c "import pandas as pd; df = pd.read_parquet('data/processed/survey_features.parquet'); print(df.head()); print('Rows:', len(df))"
   ```
3. **Delete the raw CSV** (the script does this automatically, but verify):
   ```powershell
   del data\raw\survey\responses.csv
   ```

---

## E. Stage 2 – Fused Cohort Training (`backend/2_fuse_and_train_cohort.py`)

1. **Run the fused training pipeline** (this will also train the behavioral‑archetype model):
   ```powershell
   python backend/2_fuse_and_train_cohort.py
   ```
   - Loads `data/processed/survey_features.parquet` and merges it with the Stage 1 public feature matrix.
   - If `data/validated_cohort_responses.csv` exists, its rows are appended before training.
   - **No synthetic bootstrap data** is generated – the pipeline aborts with `FileNotFoundError` if the real survey parquet is missing.
   - Trains:
     * `cdrs_model` – XGBoost **classifier** predicting defect risk (`y_defect`).
     * `pvi_model` – XGBoost **regressor** predicting project‑velocity index (`y_velocity`).
     * `archetype_kmeans` – K‑means (k=4) on standardized `hum_*` constructs.
     * `archetype_classifier` – XGBoost classifier (with SHAP explainer) mapping new respondents to the four archetype labels.
   - Saves a single bundle:
     ```
     data/model/cohort_xgb_shap_models.joblib
     ```
2. **Inspect the saved model bundle** (optional):
   ```powershell
   python -c "import joblib; bundle = joblib.load('data/model/cohort_xgb_shap_models.joblib'); print(bundle.keys())"
   ```
3. **Run unit tests for Stage 2**:
   ```powershell
   python -m pytest tests/test_stage2_fused.py -q
   ```

---

## F. Stage 3 – Evaluation & Ablation (`backend/3_evaluate_and_validate.py`)

1. **Execute the evaluation script** (performs 5‑fold `GroupKFold` grouped by the anonymous `team_*` IDs):
   ```powershell
   python backend/3_evaluate_and_validate.py
   ```
   - Benchmarks three model variants:
     * **Technical‑Only** – features from DevGPT/GH‑Archive only.
     * **Human‑Only** – the `hum_*` constructs alone.
     * **Fused MMSTV** – full concatenated feature set.
   - Produces:
     * `data/evaluation/ablation_benchmark.json`
     * ROC/PR curves saved under `data/evaluation/figures/`.
2. **Verify the benchmark file**:
   ```powershell
   type data\evaluation\ablation_benchmark.json | more
   ```
3. **Run the evaluation test suite**:
   ```powershell
   python -m pytest tests/test_stage3_evaluation.py -q
   ```

---

## G. End‑to‑End Test (`tests/test_end_to_end.py`)

The repository includes a single comprehensive integration test that runs the whole pipeline:
```powershell
python -m pytest tests/test_end_to_end.py -q
```
It checks that:
- The real survey parquet is loaded (no synthetic fallback).
- All three stages complete without errors.
- The archetype model produces a label for every record.
- The Streamlit chart PNGs are generated and saved.

---

## H. Streamlit UI (`frontend/5_app_frontend.py`)

1. **Launch the UI**:
   ```powershell
   streamlit run frontend/5_app_frontend.py
   ```
2. **Key UI tabs**:
   - **Tab 1 – Overview**: Shows aggregated cohort statistics, model performance, and the **Human‑AI Behavioral Archetype** label for the current respondent (including cohort percentage and defect/rework rates). 
   - **Tab 2 – Diagnostics**: Lets a user upload a new survey CSV (anonymous format) and instantly receives predicted `cdrs` risk, `pvi` velocity, and archetype classification with SHAP explanations.
   - **Tab 3 – Figures**: Provides download buttons for publication‑ready PNGs (Figure 1‑5). *Figure 5* is the newly added “Human‑AI Behavioral Archetypes” chart (300 DPI). 
3. **Retraining from the UI**:
   - After new live submissions are appended to `data/validated_cohort_responses.csv`, click the **"Retrain XGBoost Models on Live Cohort Data"** button in the sidebar. This re‑runs Stage 2 and Stage 3 only; **`run_all.py` is not needed again**.

---

## I. One‑Time Full Pipeline Execution (`run_all.py`)

- **When to use**: After the initial environment set‑up and once the real survey parquet is present.
- **Command**:
  ```powershell
  python run_all.py
  ```
- The script sequentially calls Stage 1 → Stage 2 → Stage 3 → tests. It is **intended to be run once**; subsequent data updates are handled via the UI retrain button.

---

## J. Maintenance & PII Safety

1. **Never commit** raw `responses.csv` or any column containing GitHub handles/URLs. The repository already excludes these files via `.gitignore`.
2. **When adding new survey data**:
   - Append rows to `data/validated_cohort_responses.csv`.
   - Run the UI retrain button **or** `python backend/2_fuse_and_train_cohort.py` manually.
3. **Model versioning** – after a successful retrain, tag the repository:
   ```powershell
   git add data/model/cohort_xgb_shap_models.joblib
   git commit -m "Retrain models on live cohort (date)"
   git tag -a v1.1-$(Get-Date -Format yyyyMMdd) -m "New cohort version"
   ```
4. **Backup artefacts** (`*.parquet`, `*.joblib`, `*.json`) to a secure location separate from the code repo.
5. **Run pre‑commit** before any push to keep style consistent.

---

## K. CI/CD (Optional)

If you integrate with GitHub Actions or Azure Pipelines, a minimal workflow may look like:
```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.12'
      - name: Install dependencies
        run: |
          python -m venv .venv
          .\.venv\Scripts\activate
          pip install -r requirements.txt
      - name: Run end‑to‑end test
        run: |
          .\.venv\Scripts\activate
          pytest -q tests/test_end_to_end.py
```
This ensures that any PR does not break the full pipeline.

---

## L. Troubleshooting Quick Reference

| Symptom | Likely Cause | Fix |
|---------|--------------|-----|
| `FileNotFoundError: survey_features.parquet` | Survey processing not run or file deleted. | Run `python scripts/process_survey.py` again. |
| `KeyError: 'archetype'` in UI | UI version out of sync with model bundle. | Re‑run `backend/2_fuse_and_train_cohort.py` and restart Streamlit. |
| SHAP explainer returns `None` | Model bundle corrupted. | Delete `data/model/cohort_xgb_shap_models.joblib` and retrain. |
| Tests time out (> 2 min) | Large Stage 1 compute on low‑spec machine. | Increase the `WaitMsBeforeAsync` timeout or run Stage 1 separately on a more powerful node. |

---

## M. Frequently Asked Questions (FAQ)

1. **Do I need the synthetic bootstrap data anymore?**
   - No. All scripts have been stripped of the bootstrap generator. The pipeline aborts if the real parquet is missing.
2. **Can I add new survey items?**
   - Only if they are part of the core anonymous design (S1‑S5). Updating the schema requires changes in `mmstv/survey/psychometrics.py` and the downstream feature‑engineering code.
3. **Why is `run_all.py` run once?**
   - Stage 1 (public data) is static; only Stage 2 needs to be refreshed when new survey rows arrive.
4. **Where are the SHAP visualisations stored?**
   - Under `data/evaluation/figures/` as PNG files (e.g., `shap_summary.png`).
5. **How is anonymity guaranteed?**
   - All PII columns are dropped immediately after factorisation, and the raw CSV is deleted. The processed parquet contains only the anonymised `team_*` IDs.

---

## N. Glossary

- **XGBoost** – Gradient‑boosted tree implementation used for both classification and regression.
- **SHAP** – Explainable AI method; `TreeExplainer` provides feature‑level contribution values.
- **GroupKFold** – Cross‑validation that respects team grouping to avoid data leakage.
- **Behavioural Archetype** – Cluster label derived from `hum_*` constructs (4 clusters).
- **PVI** – Project Velocity Index, predicted by the XGBoost regressor.
- **CDRS** – Code Defect Risk Score, predicted probability of a high‑bug outcome.

---

## O. References (Cited Literature)

1. Xiao et al., *AI‑Code Ratio*, MSR 2024.
2. Nagappan & Ball, *Relative Code Churn*, ICSE 2005.
3. Forsgren et al., *PR Review Turnaround Latency*, Accelerate/DORA 2018.
4. Vroom, *Reverse Scoring & Likert Normalisation*, 1964.
5. Cronbach, *Reliability Coefficient*, 1951.
6. Additional domain‑specific citations are listed in `docs/literature.bib`.

---

## P. Contact & Contribution

- **Maintainer**: Ashish (ash i3) – `ash@your‑org.com`
- **Issue Tracker**: <https://github.com/your‑org/MMSTV/issues>
- **Pull‑Request Guidelines**: Follow the standard GitHub flow, run `pytest -q` locally, and ensure no raw PII files are added.

---

## Q. Future Roadmap (High‑Level)

- Integrate real‑time GH Archive streaming.
- Add optional Bayesian calibration of XGBoost outputs.
- Provide a Docker image for one‑click reproducibility.

---

## R–Z. (Optional placeholders for future extensions)

These letters are reserved for any future additions (e.g., R = Remote deployment, S = Scaling, T = Telemetry, …). They are intentionally left empty now to keep the document A‑Z‑shaped while focusing on the current scope.

---

*End of workflow documentation.*