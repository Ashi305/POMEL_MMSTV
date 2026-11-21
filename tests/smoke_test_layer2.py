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
from mmstv.data.cohort_github import aggregate  # noqa: E402
from mmstv.fusion.extension import attach_human_features, build_cohort  # noqa: E402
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
                elif it.code == "ID_GH":
                    r[title] = f"@Dev{t}_{m}"
                elif it.code == "ID_REPO":
                    r[title] = f"https://github.com/Uni/Team{t}.git"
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


def synth_repo(t, per_team=4):
    commits, prs = [], []
    for m in range(per_team):
        for k in range(int(rng.integers(5, 30))):
            commits.append(dict(sha=f"{t}{m}{k}", login=f"Dev{t}_{m}", date=f"2026-09-{1 + k % 28:02d}T10:00:00Z",
                                message=("fix crash in parser" if rng.random() < 0.2 else "add feature"), parents=1,
                                additions=int(rng.integers(5, 400)), deletions=int(rng.integers(0, 100))))
        for k in range(int(rng.integers(1, 6))):
            prs.append(dict(number=len(prs) + 1, login=f"Dev{t}_{m}", created_at="2026-09-02T10:00:00Z",
                            merged_at="2026-09-03T10:00:00Z" if rng.random() < 0.8 else None, closed_at=None,
                            additions=int(rng.integers(10, 900)), deletions=int(rng.integers(0, 200)), changed_files=3,
                            commits=2, reviews=[dict(login=f"Dev{t}_0", state="APPROVED",
                                                     submitted_at="2026-09-02T20:00:00Z")]))
    return {"repo": f"Uni/Team{t}", "commits": commits, "prs": prs,
            "workflow_runs": [dict(conclusion=rng.choice(["success", "failure"])) for _ in range(10)], "bug_issues": []}


def main():
    raw = synth_responses()
    feats, report = process(raw)
    cl = report["cleaning"]
    assert cl["dropped_no_consent"] == 1 and cl["dropped_duplicates"] >= 1, cl
    assert feats["repo"].str.fullmatch(r"uni/team\d+").all() and feats["author"].str.startswith("dev").all()
    rel = {r["construct"]: r["alpha"] for r in report["reliability"]}
    assert rel["vroom_E"] > 0.6 and rel["mlq_transformational"] > 0.6, rel
    assert feats["hum_vroom_M"].between(0, 1).all() and feats["hum_verify_effort"].between(0, 1).all()

    gh = pd.concat([aggregate(synth_repo(t)) for t in range(40)], ignore_index=True)
    assert {"coh_repo_top_reviewer_share", "coh_fix_commit_share", "churn_total"} <= set(gh.columns)

    # attach_human_features must never duplicate technical rows, even with several respondents per repo
    tech = pd.DataFrame({"repo": ["Uni/Team1", "uni/team1", "x/y"], "unit_id": [1, 2, 3]})
    fused = attach_human_features(tech, feats, on="repo")
    assert len(fused) == 3 and fused["hum_vroom_E"].notna().sum() == 2

    cohort = build_cohort(feats, gh)
    assert cohort["coh_matched"].mean() > 0.9 and cohort["pvi"].notna().all()
    assert not cohort["author"].str.startswith("dev").any(), "handles must be pseudonymised"
    cohort.to_parquet(C.PROC / "cohort.parquet")

    cv = xgb_model.run_task("code_defect_risk", cohort, verbose=False)
    assert cv and cv["roc_auc"] > 0.6, cv
    assert any(f.startswith("hum_") for f in json.loads((C.MODELS / "code_defect_risk" / "features.json").read_text()))
    xgb_model.run_task("proj_velocity", cohort, verbose=False)
    g = gnn_model.run_task("code_defect_risk", cohort, epochs=60, verbose=False)
    assert g["n_developer_nodes"] > 100 and g["human_features_on_dev_nodes"] > 5

    res = benchmark.run_all(cohort, repeats=3, verbose=False)
    up = res["uplift"]["code_defect_risk"]
    assert up["scores"]["fused"]["mean"] > up["scores"]["technical"]["mean"], up   # planted human effect is found
    coef = res["cdrs_logistic"]["coef"]
    assert coef["hum_team_mlq_transformational"] < 0 and coef["hum_team_span_of_control"] > 0, coef
    assert "rho_pvi_velocity" in res["pvi_validation"]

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
