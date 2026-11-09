"""One entry point:  python run_pipeline.py --steps build,xgb,gnn"""
import argparse

import pandas as pd

from mmstv import config as C
from mmstv.models.common import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devgpt-dir", default=str(C.RAW_DEVGPT))
    ap.add_argument("--gharchive-dir", default=str(C.RAW_GHA))
    ap.add_argument("--steps", default="build,xgb,gnn")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--gnn-epochs", type=int, default=300)
    a = ap.parse_args()
    steps = a.steps.split(",")

    if "build" in steps:
        from mmstv.features.build_dataset import build
        build(a.devgpt_dir, a.gharchive_dir)
    tables = {t: pd.read_parquet(C.PROC / f"{t}.parquet") for t in ("chats", "prs")
              if (C.PROC / f"{t}.parquet").exists()}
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
            gnn_model.run_task(name, df, epochs=a.gnn_epochs)


if __name__ == "__main__":
    main()
