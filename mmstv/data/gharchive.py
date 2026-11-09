"""GH Archive: stream hourly event dumps, keep only events for repos that appear in DevGPT,
store a compact per-hour file, then aggregate to per-repo activity features.

Raw hourly dumps are NOT stored (they are hundreds of MB each); they are streamed and filtered.
"""
from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

WANTED = {
    "PushEvent", "PullRequestEvent", "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent", "IssuesEvent", "IssueCommentEvent",
}


def _compact(ev: dict) -> dict:
    t = ev["type"]
    p = ev.get("payload") or {}
    out = {"t": ev.get("created_at"), "type": t, "repo": ev["repo"]["name"],
           "actor": (ev.get("actor") or {}).get("login")}
    if t == "PushEvent":
        out["n_commits"] = p.get("distinct_size", p.get("size", 0))
    elif t == "PullRequestEvent":
        pr = p.get("pull_request") or {}
        out.update(action=p.get("action"), merged=bool(pr.get("merged")),
                   additions=pr.get("additions"), deletions=pr.get("deletions"),
                   changed_files=pr.get("changed_files"), pr_commits=pr.get("commits"))
    else:
        out["action"] = p.get("action")
    return out


def fetch_hour(day: str, hour: int, repos: set[str], out_dir: Path, retries: int = 3) -> Path:
    out = Path(out_dir) / f"{day}-{hour}.jsonl.gz"
    if out.exists():
        return out
    url = f"https://data.gharchive.org/{day}-{hour}.json.gz"
    last = None
    for _ in range(retries):
        try:
            tmp = out.with_suffix(".tmp")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with gzip.GzipFile(fileobj=r.raw) as gz, gzip.open(tmp, "wt", encoding="utf-8") as fo:
                    for line in gz:
                        try:
                            ev = json.loads(line)
                        except Exception:
                            continue
                        if ev.get("type") in WANTED and ev.get("repo", {}).get("name") in repos:
                            fo.write(json.dumps(_compact(ev)) + "\n")
            tmp.replace(out)
            return out
        except Exception as e:  # network hiccup: retry
            last = e
    raise RuntimeError(f"failed {url}: {last}")


def download_range(start: str, end: str, hours, repos: set[str], out_dir: Path, workers: int = 4):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    jobs = []
    d = d0
    while d <= d1:
        jobs += [(d.isoformat(), h) for h in hours]
        d += timedelta(days=1)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_hour, day, h, repos, out_dir): (day, h) for day, h in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
                print(f"[{done}/{len(jobs)}] ok {futs[f]}")
            except Exception as e:
                print(f"[{done}/{len(jobs)}] FAILED {futs[f]}: {e}")


def load_events(gha_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(Path(gha_dir).glob("*.jsonl.gz")):
        try:
            frames.append(pd.read_json(p, lines=True, compression="gzip"))
        except ValueError:
            continue  # empty file
    if not frames:
        return pd.DataFrame()
    ev = pd.concat(frames, ignore_index=True)
    ev["t"] = pd.to_datetime(ev["t"], utc=True, errors="coerce")
    return ev


def aggregate_repo_activity(ev: pd.DataFrame) -> pd.DataFrame:
    """Per-repo activity over the sampled GH Archive window. Index = repo name."""
    if ev.empty:
        return pd.DataFrame()
    for c in ("action", "merged", "additions", "deletions", "n_commits"):
        if c not in ev:
            ev[c] = None
    g = ev.groupby("repo")
    res = pd.DataFrame(index=g.size().index)
    push = ev[ev["type"] == "PushEvent"].groupby("repo")
    pr = ev[ev["type"] == "PullRequestEvent"]
    res["gh_event_total"] = g.size()
    res["gh_active_actors"] = g["actor"].nunique()
    res["gh_active_hours"] = ev.assign(h=ev["t"].dt.floor("h")).groupby("repo")["h"].nunique()
    res["gh_push_events"] = push.size()
    res["gh_commits_pushed"] = push["n_commits"].sum()
    res["gh_prs_opened"] = pr[pr["action"] == "opened"].groupby("repo").size()
    closed = pr[pr["action"] == "closed"]
    res["gh_prs_merged"] = closed[closed["merged"] == True].groupby("repo").size()  # noqa: E712
    res["gh_prs_closed_unmerged"] = closed[closed["merged"] != True].groupby("repo").size()  # noqa: E712
    res["gh_reviews"] = ev[ev["type"] == "PullRequestReviewEvent"].groupby("repo").size()
    res["gh_review_comments"] = ev[ev["type"] == "PullRequestReviewCommentEvent"].groupby("repo").size()
    iss = ev[ev["type"] == "IssuesEvent"]
    res["gh_issues_opened"] = iss[iss["action"] == "opened"].groupby("repo").size()
    res["gh_issue_comments"] = ev[ev["type"] == "IssueCommentEvent"].groupby("repo").size()
    sized = pr.dropna(subset=["additions", "deletions"])
    res["gh_pr_mean_churn"] = (sized["additions"] + sized["deletions"]).groupby(sized["repo"]).mean()
    res = res.fillna({c: 0 for c in res.columns if c != "gh_pr_mean_churn"})
    res["gh_commits_per_push"] = res["gh_commits_pushed"] / res["gh_push_events"].clip(lower=1)
    res["gh_reviews_per_pr"] = res["gh_reviews"] / res["gh_prs_opened"].clip(lower=1)
    closed_n = res["gh_prs_merged"] + res["gh_prs_closed_unmerged"]
    res["gh_pr_merge_rate"] = (res["gh_prs_merged"] / closed_n).where(closed_n > 0)
    res["gh_covered"] = 1
    return res
