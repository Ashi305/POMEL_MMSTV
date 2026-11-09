"""Where the human / socio-technical layer plugs in later (NOT implemented now).

Later, create a DataFrame of human features keyed by an id that exists in the technical tables
(e.g. `author` or `repo` in data/processed/chats.parquet / prs.parquet), name its columns with
the prefix `hum_` (hum_vroom_E, hum_mlq_transformational, hum_span_of_control, ...) and call
`attach_human_features`. XGBoost and the GNN already include any `hum_*` column automatically
(see EXTRA_FEATURE_PREFIXES in mmstv/config.py), so no model code has to change.
"""
import pandas as pd


def attach_human_features(tech: pd.DataFrame, human: pd.DataFrame, on: str = "author") -> pd.DataFrame:
    bad = [c for c in human.columns if c != on and not c.startswith("hum_")]
    if bad:
        raise ValueError(f"Human feature columns must start with 'hum_': {bad}")
    return tech.merge(human, on=on, how="left")
