"""End-to-end smoke test of the socio-technical layer on SYNTHETIC data.

    python tests/smoke_test_layer2.py

!!! The responses and repositories generated here are fake. They exist only to prove that the code runs and that
!!! a known, planted effect is recovered with the right sign. Everything is written to a temporary directory;
!!! nothing touches data/processed or models_out, and none of these numbers may be reported as results.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmstv import config as C  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="mmstv_smoke_"))
C.PROC, C.MODELS = TMP / "processed", TMP / "models_out"          # redirect every output
C.PROC.mkdir(parents=True)

from mmstv.survey.instrument import ITEMS, LIKERT, BUGS, REWORK, VELOCITY, ROLES, TEAM_SIZES  # noqa: E402
from mmstv.survey.psychometrics import process  # noqa: E402
from mmstv.fusion.extension import build_cohort  # noqa: E402
from mmstv.models import benchmark, xgb_model, gnn_model  # noqa: E402

benchmark.OUT = C.MODELS / "socio_technical"
rng = np.random.default_rng(0)


def synth_responses(n_teams=40, per_team=4):
    rows = []
    for t in range(n_teams):
        lead = rng.normal()               # team leadership quality
        span = rng.normal()               # team review overload
        for m in range(per_team):
            E, I, V = rng.normal(size=3) + 0.5 * lead * np.array([0, 1, 0])
            verify = 0.6 * (E + I + V) / 3 + rng.normal(scale=0.6)
            risk = -0.9 * I - 0.8 * lead + 0.8 * span - 0.6 * verify + rng.normal(scale=0.8)
            lik = lambda mu: LIKERT[int(np.clip(np.round(3 + mu + rng.normal(scale=0.7)), 1, 5)) - 1]
            r = {"Timestamp": f"2026-10-{1 + t % 28:02d} 10:{m:02d}:00",
                 "CONSENT: I have read the description above and agree to take part in this study.": "Yes, I agree"}
            for it in ITEMS:
                title = f"{it.code}: {it.text}"
                mu = {"vroom_E": E, "vroom_I": I, "vroom_V": V, "verify_effort": verify,
                      "mlq_transformational": lead, "mlq_passive": -lead, "span_of_control": span}.get(it.construct, 0.0)
                if it.reverse:
                    mu = -mu
                if it.kind == "likert":
                    r[title] = lik(mu)
                elif it.code == "ID_TEAM":
                    r[title] = f"TEAM{t}"
                elif it.code == "ID_ROLE":
                    r[title] = ROLES[m % len(ROLES)]
                elif it.code == "ID_SIZE":
                    r[title] = TEAM_SIZES[min(per_team - 2, 4)]
                elif it.code == "SPAN_LEAD_RATIO":
                    r[title] = "Yes" if span > 0 else "No"
                elif it.code == "OUTCOME_BUGS":
                    r[title] = BUGS[int(np.clip(np.round(1.3 + risk), 0, 3))]
                elif it.code == "OUTCOME_REWORK":
                    r[title] = REWORK[int(np.clip(np.round(1.2 + 0.7 * risk), 0, 3))]
                elif it.code == "OUTCOME_VELOCITY":
                    r[title] = VELOCITY[int(np.clip(np.round(1.5 + 0.6 * risk + 0.5 * span), 0, 3))]
            rows.append(r)
    rows.append(dict(rows[0]))                                     # a duplicate submission
    rows.append({**rows[1], "CONSENT: I have read the description above and agree to take part in this study.": "No"})
    return pd.DataFrame(rows)


def main():
    raw = synth_responses()
    feats, report = process(raw)
    cl = report["cleaning"]
    assert cl["dropped_no_consent"] == 1, cl
    assert feats["team_code"].str.fullmatch(r"TEAM\d+").all()
    rel = {r["construct"]: r["alpha"] for r in report["reliability"]}
    assert rel["vroom_E"] > 0.6 and rel["mlq_transformational"] > 0.6, rel
    assert feats["hum_vroom_M"].between(0, 1).all() and feats["hum_verify_effort"].between(0, 1).all()

    cohort = build_cohort(feats)
    assert cohort["team_code"].nunique() == 40
    assert "team_code" in cohort and "repo" not in cohort
    cohort.to_parquet(C.PROC / "cohort.parquet")

    cv = xgb_model.run_task("code_defect_risk", cohort, verbose=False)
    assert cv and cv["roc_auc"] > 0.6, cv
    assert any(f.startswith("hum_") for f in json.loads((C.MODELS / "code_defect_risk" / "features.json").read_text()))
    xgb_model.run_task("proj_velocity", cohort, verbose=False)
    g = gnn_model.run_task("code_defect_risk", cohort, epochs=60, verbose=False)
    assert g["n_units"] == len(cohort)

    res = benchmark.run_all(cohort, repeats=3, verbose=False)
    up = res["uplift"]["code_defect_risk"]
    assert "human" in up["scores"] and up["scores"]["human"]["mean"] > 0.5, up
    coef = res["cdrs_logistic"]["coef"]
    assert coef["hum_team_mlq_transformational"] < 0 and coef["hum_team_span_of_control"] > 0, coef

    sys.argv = ["make_google_form.py"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("mgf", ROOT / "scripts" / "make_google_form.py")
    mgf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mgf)
    gs = mgf.apps_script()
    assert "createMmstvForm" in gs and all(it.code in gs for it in ITEMS)
    print(f"SMOKE TEST PASSED (synthetic data only; outputs in {TMP})")
    print("  synthetic uplift (AUC):", {k: round(v["mean"], 3) for k, v in up["scores"].items()})


if __name__ == "__main__":
    main()
