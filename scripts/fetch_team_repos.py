"""Download GitHub activity for every team repository named in the survey (roadmap Phase 1, step 3).

    set GITHUB_TOKEN=<a personal access token>          (PowerShell: $env:GITHUB_TOKEN="...")
    python scripts/fetch_team_repos.py                   # repos taken from data/processed/survey_features.parquet
    python scripts/fetch_team_repos.py --repos org/a org/b

Raw JSON is cached in data/raw/cohort_github/ (re-runs skip finished repos; --refresh re-downloads).
The aggregated table is written to data/processed/cohort_github.parquet.
Private team repositories need a token that can read them.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmstv import config as C  # noqa: E402
from mmstv.data.cohort_github import GitHub, aggregate_cache, fetch_repo  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", help="owner/name list (default: repos in survey_features.parquet)")
    ap.add_argument("--cache-dir", default=str(C.RAW_COHORT))
    ap.add_argument("--out", default=str(C.PROC / "cohort_github.parquet"))
    ap.add_argument("--max-prs", type=int, default=500)
    ap.add_argument("--max-commits", type=int, default=2000)
    ap.add_argument("--commit-stats", type=int, default=500, help="commits per repo to fetch line counts for")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    repos = a.repos
    if not repos:
        sf = C.PROC / "survey_features.parquet"
        if not sf.exists():
            sys.exit("No --repos given and no survey_features.parquet yet. Run scripts/process_survey.py first.")
        repos = sorted(pd.read_parquet(sf)["repo"].dropna().unique())
    repos = [r for r in repos if r and "/" in r]
    gh = GitHub()
    for i, r in enumerate(repos, 1):
        print(f"[{i}/{len(repos)}] {r}")
        fetch_repo(r, Path(a.cache_dir), gh, a.max_prs, a.max_commits, a.commit_stats, a.refresh)
    agg = aggregate_cache(Path(a.cache_dir))
    if agg.empty:
        sys.exit("Nothing aggregated (no accessible repositories).")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(a.out)
    print(f"wrote {a.out}: {len(agg)} developer rows across {agg['repo'].nunique()} repositories")


if __name__ == "__main__":
    main()
