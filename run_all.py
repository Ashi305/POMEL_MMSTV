"""Single-command entrypoint for the refactored anonymous MMSTV pipeline.

Runs:
  1. Stage 1 — Public DevGPT + GHArchive XGBoost & empirical priors
  2. Stage 2 — Behavioral alignment & XGBoost + Tree SHAP training
  3. Stage 3 — Cronbach's alpha reliability & 5-fold GroupKFold SPACE ablation
  4. Automated pytest suite (tests/test_end_to_end.py)
  5. Prints the Streamlit launch command
"""
from __future__ import annotations

import importlib
import subprocess
import sys

stage1 = importlib.import_module("backend.1_train_public_devgpt")
stage2 = importlib.import_module("backend.2_fuse_and_train_cohort")
stage3 = importlib.import_module("backend.3_evaluate_and_validate")


def main() -> None:
    print("=== 1/4 Training Stage 1 (Public DevGPT + GHArchive XGBoost & Priors) ===")
    stage1.train_public_stage1(verbose=True)

    print("\n=== 2/4 Training Stage 2 (Behavioral Alignment & XGBoost + Tree SHAP) ===")
    stage2.train_stage2_models(verbose=True)

    print("\n=== 3/4 Running Stage 3 (Reliability & SPACE Ablation Benchmark) ===")
    stage3.run_evaluation_and_benchmark(verbose=True)

    print("\n=== 4/4 Running Automated Pytest Suite ===")
    res = subprocess.run([sys.executable, "-m", "pytest", "tests/test_end_to_end.py", "-v"], check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)

    print("\nAll stages and automated tests passed!")
    print("Launch the Streamlit diagnostic UI with:")
    print("  streamlit run frontend/5_app_frontend.py")


if __name__ == "__main__":
    main()
