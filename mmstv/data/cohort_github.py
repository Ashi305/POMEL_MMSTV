"""Mine the survey teams' own GitHub repositories (roadmap Phase 1, step 3).

Survey respondents do not appear in DevGPT, so their technical telemetry has to come from their team repositories.
`fetch_repo` pulls commits, pull requests (with size and reviews), workflow runs and bug-labelled issues through the
GitHub REST API and caches the raw JSON; `aggregate` turns the cache into one row per (repo, author) with
developer-level `coh_*` features and team-level `coh_repo_*` features.

Only observed values are used. Missing information stays missing (NaN), never zero-filled.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://api.github.com"
FIX_RE = re.compile(r"\b(fix(e[sd]|ing)?|bug(fix)?|hotfix|revert(ed)?|patch(ed)?|repair(ed)?|broken|crash)\b", re.I)


# ------------------------------------------------------------------ fetching
class GitHub:
    def __init__(self, token: str | None = None, verbose: bool = True):
        import requests
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                               "User-Agent": "mmstv-research-pipeline"})
        token = token or os.environ.get("GITHUB_TOKEN")
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"
        self.verbose = verbose

    def get(self, url, params=None):
        for attempt in range(5):
            r = self.s.get(url if url.startswith("http") else API + url, params=params, timeout=60)
            if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
                wait = max(int(r.headers.get("X-RateLimit-Reset", time.time() + 60)) - int(time.time()), 1) + 2
                if self.verbose:
                    print(f"    rate limit reached, waiting {wait}s (set GITHUB_TOKEN for 5,000 requests/hour)")
                time.sleep(min(wait, 3700))
                continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            return r
        return r

    def paged(self, url, params=None, limit=None):
        params = dict(params or {}, per_page=100)
        out, nxt = [], url
        while nxt:
            r = self.get(nxt, params if nxt == url else None)
            if r.status_code != 200:
                break
            data = r.json()
            data = data.get("workflow_runs", data) if isinstance(data, dict) else data
            out += data
            if limit and len(out) >= limit:
                return out[:limit]
            nxt = r.links.get("next", {}).get("url")
        return out


def fetch_repo(repo: str, cache_dir: Path, gh: GitHub | None = None, max_prs: int = 500, max_commits: int = 2000,
               commit_stats: int = 500, refresh: bool = False) -> dict | None:
    """Download one repository's activity into cache_dir/<owner>__<name>.json and return it."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / (repo.replace("/", "__") + ".json")
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    gh = gh or GitHub()
    meta = gh.get(f"/repos/{repo}")
    if meta.status_code != 200:
        print(f"  {repo}: not accessible ({meta.status_code}); private repositories need a token with read access")
        return None
    out = {"repo": repo, "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(), "meta": {
        k: meta.json().get(k) for k in ("full_name", "created_at", "pushed_at", "default_branch", "size", "language")}}
    commits = gh.paged(f"/repos/{repo}/commits", limit=max_commits)
    for c in commits[:commit_stats]:                    # per-commit line counts (one request each)
        r = gh.get(f"/repos/{repo}/commits/{c['sha']}")
        if r.status_code == 200:
            st = r.json().get("stats", {})
            c["_additions"], c["_deletions"] = st.get("additions"), st.get("deletions")
            c["_files"] = len(r.json().get("files", []))
    out["commits"] = [dict(sha=c["sha"], login=(c.get("author") or {}).get("login"),
                           name=c["commit"]["author"].get("name"), date=c["commit"]["author"].get("date"),
                           message=c["commit"].get("message", "")[:500], parents=len(c.get("parents", [])),
                           additions=c.get("_additions"), deletions=c.get("_deletions"), files=c.get("_files"))
                      for c in commits]
    prs = gh.paged(f"/repos/{repo}/pulls", {"state": "all"}, limit=max_prs)
    pr_rows = []
    for p in prs:
        det = gh.get(f"/repos/{repo}/pulls/{p['number']}")
        det = det.json() if det.status_code == 200 else {}
        revs = gh.paged(f"/repos/{repo}/pulls/{p['number']}/reviews")
        pr_rows.append(dict(number=p["number"], login=(p.get("user") or {}).get("login"), created_at=p.get("created_at"),
                            closed_at=p.get("closed_at"), merged_at=p.get("merged_at"),
                            additions=det.get("additions"), deletions=det.get("deletions"),
                            changed_files=det.get("changed_files"), commits=det.get("commits"),
                            body_chars=len(p.get("body") or ""),
                            reviews=[dict(login=(r.get("user") or {}).get("login"), state=r.get("state"),
                                          submitted_at=r.get("submitted_at")) for r in revs]))
    out["prs"] = pr_rows
    runs = gh.paged(f"/repos/{repo}/actions/runs", limit=1000)
    out["workflow_runs"] = [dict(conclusion=r.get("conclusion"), created_at=r.get("created_at"),
                                 event=r.get("event")) for r in runs]
    bugs = gh.paged(f"/repos/{repo}/issues", {"state": "all", "labels": "bug"}, limit=1000)
    out["bug_issues"] = [dict(number=i["number"], created_at=i.get("created_at"))
                         for i in bugs if "pull_request" not in i]
    f.write_text(json.dumps(out))
    return out


# ------------------------------------------------------------------ aggregation
def _ts(s):
    return pd.to_datetime(s, utc=True, errors="coerce")


def aggregate(raw: dict) -> pd.DataFrame:
    """One row per (repo, author login) with developer- and team-level telemetry."""
    repo = raw["repo"].lower()
    cm = pd.DataFrame(raw.get("commits", []))
    pr = pd.DataFrame(raw.get("prs", []))
    runs = pd.DataFrame(raw.get("workflow_runs", []))
    if cm.empty:
        cm = pd.DataFrame(columns=["login", "date", "message", "parents", "additions", "deletions"])
    if pr.empty:
        pr = pd.DataFrame(columns=["login", "created_at", "merged_at", "additions", "deletions", "changed_files", "reviews"])
    cm["login"] = cm["login"].str.lower()
    pr["login"] = pr["login"].str.lower()
    # automation accounts (dependabot[bot], github-actions[bot], ...) are not developers
    cm = cm[~cm["login"].fillna("").str.endswith("[bot]")].copy()
    pr = pr[~pr["login"].fillna("").str.endswith("[bot]")].copy()
    cm["is_fix"] = cm["message"].fillna("").map(lambda m: bool(FIX_RE.search(m.split("\n")[0])))
    cm["is_merge"] = cm["parents"].fillna(1) > 1
    cm["date"] = _ts(cm["date"])
    cm["churn"] = pd.to_numeric(cm["additions"], errors="coerce") + pd.to_numeric(cm["deletions"], errors="coerce")
    pr["churn"] = pd.to_numeric(pr["additions"], errors="coerce") + pd.to_numeric(pr["deletions"], errors="coerce")
    pr["created_at"], pr["merged_at"] = _ts(pr["created_at"]), _ts(pr["merged_at"])

    def first_review_hours(row):
        ts = [_ts(r.get("submitted_at")) for r in (row["reviews"] or []) if r.get("login") and
              str(r.get("login")).lower() != row["login"]]
        ts = [t for t in ts if pd.notna(t)]
        return (min(ts) - row["created_at"]).total_seconds() / 3600 if ts and pd.notna(row["created_at"]) else np.nan

    pr["first_review_h"] = pr.apply(first_review_hours, axis=1) if len(pr) else pd.Series(dtype=float)
    reviews = pd.DataFrame([dict(pr_login=p["login"], login=str(r.get("login") or "").lower())
                            for _, p in pr.iterrows() for r in (p["reviews"] or [])
                            if r.get("login") and str(r.get("login")).lower() != p["login"]
                            and not str(r.get("login")).lower().endswith("[bot]")])
    first_merge = pr["merged_at"].min() if len(pr) else pd.NaT
    # ---------- team level ----------
    non_merge = cm[~cm["is_merge"]]
    team = {
        "coh_repo_commits": len(non_merge),
        "coh_repo_contributors": non_merge["login"].nunique(),
        "coh_repo_prs": len(pr),
        "coh_repo_pr_merge_rate": pr["merged_at"].notna().mean() if len(pr) else np.nan,
        "coh_repo_pr_churn_median": pr["churn"].median() if len(pr) else np.nan,
        "coh_repo_review_latency_h": pr["first_review_h"].median() if len(pr) else np.nan,
        "coh_repo_reviews_per_pr": len(reviews) / len(pr) if len(pr) else np.nan,
        "coh_repo_reviewers": reviews["login"].nunique() if len(reviews) else 0,
        # objective span of control: PRs per active reviewer and concentration of review work
        "coh_repo_prs_per_reviewer": len(pr) / reviews["login"].nunique() if len(reviews) else np.nan,
        "coh_repo_top_reviewer_share": reviews["login"].value_counts(normalize=True).iloc[0] if len(reviews) else np.nan,
        "coh_repo_fix_commit_share": non_merge["is_fix"].mean() if len(non_merge) else np.nan,
        "coh_repo_postmerge_fix_commits": int(non_merge.loc[non_merge["date"] > first_merge, "is_fix"].sum())
        if pd.notna(first_merge) else np.nan,
        "coh_repo_ci_runs": len(runs),
        "coh_repo_ci_failure_rate": (runs["conclusion"] == "failure").mean() if len(runs) else np.nan,
        "coh_repo_bug_issues": len(raw.get("bug_issues", [])),
        "coh_repo_active_weeks": non_merge["date"].dt.tz_convert(None).dt.to_period("W").nunique() if len(non_merge) else 0,
    }
    # ---------- developer level ----------
    logins = sorted(set(non_merge["login"].dropna()) | set(pr["login"].dropna()) |
                    (set(reviews["login"]) if len(reviews) else set()))
    rows = []
    for lg in logins:
        c, p = non_merge[non_merge["login"] == lg], pr[pr["login"] == lg]
        merged = p[p["merged_at"].notna()]
        commit_churn = c["churn"].sum(min_count=1)
        pr_churn = merged["churn"].sum(min_count=1)
        rows.append({"repo": repo, "author": lg, **team,
                     "coh_commits": len(c), "coh_commit_share": len(c) / max(len(non_merge), 1),
                     "coh_fix_commits": int(c["is_fix"].sum()), "coh_fix_commit_share": c["is_fix"].mean() if len(c) else np.nan,
                     "coh_commit_churn": commit_churn, "coh_commit_churn_median": c["churn"].median(),
                     "coh_prs_opened": len(p), "coh_prs_merged": len(merged),
                     "coh_pr_merge_rate": len(merged) / len(p) if len(p) else np.nan,
                     "coh_pr_churn_merged": pr_churn, "coh_pr_churn_median": p["churn"].median(),
                     "coh_pr_files_median": pd.to_numeric(p["changed_files"], errors="coerce").median(),
                     "coh_review_wait_h": p["first_review_h"].median(),
                     "coh_reviews_given": int((reviews["login"] == lg).sum()) if len(reviews) else 0,
                     "coh_active_days": c["date"].dt.date.nunique(),
                     # churn used by the PVI: commit churn if line stats were fetched, else merged-PR churn
                     "churn_total": commit_churn if pd.notna(commit_churn) else pr_churn})
    return pd.DataFrame(rows)


def aggregate_cache(cache_dir: Path) -> pd.DataFrame:
    frames = [aggregate(json.loads(f.read_text())) for f in sorted(Path(cache_dir).glob("*.json"))]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
