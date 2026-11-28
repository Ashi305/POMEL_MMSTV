"""CLI entrypoint for processing the 154-response Google Form CSV into anonymized features & psychometric report.

Usage:
    python scripts/process_survey.py --csv responses.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmstv.survey.psychometrics import ALPHA_THRESHOLD, process_survey  # noqa: E402


def _default_csv_path() -> str:
    candidate = ROOT / "data" / "raw" / "survey" / "responses.csv"
    if candidate.exists():
        return str(candidate)
    return str(ROOT / "responses.csv")


def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    ap = argparse.ArgumentParser(description="Anonymize and process MMSTV survey responses.")
    ap.add_argument("--csv", default=_default_csv_path(), help="Path to Google Form CSV export.")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "processed"), help="Output directory.")
    ap.add_argument(
        "--keep-straightliners",
        action="store_true",
        help="Keep respondents with zero variance across all Likert items.",
    )
    args = ap.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Survey CSV not found: {csv_path}")

    raw = pd.read_csv(csv_path)
    feats, report = process_survey(raw, keep_straightliners=args.keep_straightliners)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "survey_features.parquet"
    csv_out_path = out_dir / "survey_features.csv"
    report_path = out_dir / "survey_report.json"

    feats.to_parquet(parquet_path, index=False)
    feats.to_csv(csv_out_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Clean summary output
    cl = report["cleaning"]
    print("=" * 72)
    print("MMSTV Survey Psychometrics & Anonymization Summary")
    print("=" * 72)
    print(f"Input CSV        : {csv_path}")
    print(f"n_raw / n_clean  : {cl['n_raw']} / {cl['n_clean']} "
          f"(no_consent={cl['dropped_no_consent']}, incomplete={cl['dropped_incomplete']}, "
          f"straightliners={cl['dropped_straightliners']})")
    print(f"Anonymous teams  : {report['n_teams']} (team_01 .. team_{report['n_teams']:02d})")
    print("-" * 72)
    print(f"{'Construct':<18} {'Items':>5} {'N':>5} {'Alpha':>8} {'Mean':>8} {'SD':>8}  Status")
    print("-" * 72)
    for r in report["reliability"]:
        a = r["alpha"]
        a_str = f"{a:.4f}" if a is not None else "n/a"
        status = "OK (>= 0.70)" if r["alpha_ok"] else f"BELOW {ALPHA_THRESHOLD:.2f}"
        print(f"{r['construct']:<18} {r['k']:>5} {r['n']:>5} {a_str:>8} {r['mean']:>8.3f} {r['sd']:>8.3f}  {status}")
    print("-" * 72)

    h = report["harman_single_factor"]
    if "first_factor_share" in h:
        cmb_flag = "CONCERN (> 50%)" if h["cmb_concern"] else "OK (< 50%, no CMB concern)"
        print(f"Harman PCA 1st Factor Variance Share : {h['first_factor_share']:.2%}  [{cmb_flag}]")
    else:
        print(f"Harman PCA Test                      : skipped ({h.get('skipped')})")

    efa = report["efa"]
    if "cross_loading_items" in efa:
        cross = efa["cross_loading_items"]
        print(f"EFA Varimax ({efa['n_factors']} factors, |L| > {efa['loading_threshold']}) : "
              f"cross-loading items = {cross if cross else 'None (clean simple structure)'}")
    else:
        print(f"EFA Varimax                          : skipped ({efa.get('skipped')})")

    print("-" * 72)
    print(f"Saved: {parquet_path}")
    print(f"Saved: {csv_out_path}")
    print(f"Saved: {report_path}")
    print("=" * 72)
    return feats, report


if __name__ == "__main__":
    main()
