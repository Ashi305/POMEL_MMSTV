"""Central configuration and paths for the anonymous MMSTV pipeline."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
SURVEY_FEATURES_PATH = PROC_DIR / "survey_features.parquet"
SURVEY_REPORT_PATH = PROC_DIR / "survey_report.json"
VALIDATED_COHORT_CSV = DATA_DIR / "validated_cohort_responses.csv"

PUBLIC_ARTIFACTS_PATH = ARTIFACTS_DIR / "public_devgpt_artifacts.joblib"
PUBLIC_PRIORS_PATH = ARTIFACTS_DIR / "public_tech_priors.json"
STAGE2_MODELS_PATH = ARTIFACTS_DIR / "cohort_xgb_shap_models.joblib"
ABLATION_BENCHMARK_PATH = ARTIFACTS_DIR / "ablation_benchmark.json"

CHATGPT_RELEASE_UTC = "2022-11-30"
SEED = 42
ALPHA_THRESHOLD = 0.70  # Nunnally (1978) psychometric reliability threshold
