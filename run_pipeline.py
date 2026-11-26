"""One entry point.

Technical layer (public data):
    python run_pipeline.py --steps build,xgb,gnn
Socio-technical layer (after the Google Form closes):
    python scripts/process_survey.py --csv data/raw/survey/responses.csv
    python run_pipeline.py --steps cohort,xgb,gnn,benchmark

Steps
  build      DevGPT + GH Archive -> data/processed/{chats,prs,...}.parquet
  survey     Google Form CSV -> survey_features.parquet + survey_report.json
  cohort     survey_features -> anonymous-team cohort.parquet (PVI and labels)
  xgb, gnn   train every task whose table exists (DevGPT tasks and the cohort tasks)
  benchmark  technical-only vs fused uplift, hypotheses H2-H5, PVI validation, logistic CDRS
"""
import argparse
import json

import pandas as pd

from mmstv import config as C
from mmstv.models.common import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devgpt-dir", default=str(C.RAW_DEVGPT))
    ap.add_argument("--gharchive-dir", default=str(C.RAW_GHA))
    ap.add_argument("--survey-csv", default=str(C.RAW_SURVEY / "responses.csv"))
    ap.add_argument("--steps", default="build,xgb,gnn")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--gnn-epochs", type=int, default=300)
    ap.add_argument("--no-dev-nodes", action="store_true", help="GNN without developer/reviewer nodes")
    ap.add_argument("--gnn-ablation", action="store_true",
                    help="also train the GNN without developer nodes and save gnn_results_nodev.json")
    ap.add_argument("--defect-label", choices=["survey", "mined"], default="survey")
    ap.add_argument("--repeats", type=int, default=20, help="repeated grouped-CV runs in the benchmark")
    a = ap.parse_args()
    steps = a.steps.split(",")

    if "build" in steps:
        from mmstv.features.build_dataset import build
        build(a.devgpt_dir, a.gharchive_dir)
    if "survey" in steps:
        import scripts.process_survey as ps
        ps.main(["--csv", a.survey_csv])
    if "cohort" in steps:
        from mmstv.fusion.extension import build_cohort
        sf = C.PROC / "survey_features.parquet"
        if not sf.exists():
            raise SystemExit("cohort step needs data/processed/survey_features.parquet (run the survey step first)")
        cohort = build_cohort(pd.read_parquet(sf), defect_label=a.defect_label)
        cohort.to_parquet(C.PROC / "cohort.parquet")
        print(f"- cohort: {len(cohort)} respondents, {cohort['team_code'].nunique()} anonymous teams")

    def table(t):
        for f in (C.PROC / f"{t}_fused.parquet", C.PROC / f"{t}.parquet"):
            if f.exists():
                return pd.read_parquet(f)
        return None

    tables = {t: table(t) for t in ("chats", "prs", "cohort")}
    if "xgb" in steps or "gnn" in steps:
        for name in a.tasks.split(","):
            task = TASKS[name]
            df = tables.get(task["table"])
            if df is None or df.empty:
                print(f"- {name}: no {task['table']} table, skipped"); continue
            print(f"- {name}")
            if "xgb" in steps:
                from mmstv.models import xgb_model
                xgb_model.run_task(name, df)
            if "gnn" in steps:
                from mmstv.models import gnn_model
                gnn_model.run_task(name, df, epochs=a.gnn_epochs, dev_nodes=not a.no_dev_nodes)
                if a.gnn_ablation:
                    gnn_model.run_task(name, df, epochs=a.gnn_epochs, dev_nodes=False, tag="_nodev")
    if "benchmark" in steps:
        from mmstv.models.benchmark import run_all
        if tables.get("cohort") is None:
            raise SystemExit("benchmark step needs data/processed/cohort.parquet (run the cohort step first)")
        run_all(tables["cohort"], repeats=a.repeats)
    info_p = C.PROC / "build_info.json"
    if info_p.exists() and ("cohort" in steps or "survey" in steps):
        info = json.loads(info_p.read_text())
        rep = C.PROC / "survey_report.json"
        if rep.exists():
            info["survey_n"] = json.loads(rep.read_text())["cleaning"]["n_clean"]
        if (C.PROC / "cohort.parquet").exists():
            info["cohort_teams"] = int(pd.read_parquet(C.PROC / "cohort.parquet")["team_code"].nunique())
        info_p.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
