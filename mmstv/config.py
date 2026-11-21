"""Central paths and constants. Everything else imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_DEVGPT = DATA / "raw" / "devgpt"
RAW_GHA = DATA / "raw" / "gharchive"
RAW_SURVEY = DATA / "raw" / "survey"          # Google Form CSV export (never committed)
RAW_COHORT = DATA / "raw" / "cohort_github"   # GitHub API pulls of the survey teams' repositories
PROC = DATA / "processed"
MODELS = ROOT / "models_out"

CHATGPT_RELEASE = "2022-11-30"   # only conversations on/after this date are analysed
SEED = 42

# Any column whose name starts with one of these prefixes is picked up automatically
# by the XGBoost and GNN feature selectors. This is the hook for the human layer:
# add columns like hum_vroom_E, hum_mlq_transformational, hum_span_of_control later.
EXTRA_FEATURE_PREFIXES = ("hum_",)

# Calibrated Project Velocity Index: PVI = ln(1 + churn * (PVI_FLOOR + (1 - PVI_FLOOR) * v))
PVI_FLOOR = 0.15
