"""Stream public GH Archive hours and filter events to DevGPT repositories.

    python scripts/download_gharchive.py --start 2023-08-01 --end 2023-08-03
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config as C  # noqa: E402

RAW_GHA = C.DATA_DIR / "raw" / "gharchive"
WANTED = {
    "PushEvent",
    "PullRequestEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
    "IssuesEvent",
    "IssueCommentEvent",
}


def _compact(ev: dict) -> dict:
    t = ev["type"]
    p = ev.get("payload") or {}
    out = {"t": ev.get("created_at"), "type": t, "repo": ev["repo"]["name"]}
    if t == "PushEvent":
        out["n_commits"] = p.get("distinct_size", p.get("size", 0))
    elif t == "PullRequestEvent":
        pr = p.get("pull_request") or {}
        out.update(action=p.get("action"), merged=bool(pr.get("merged")),
                   additions=pr.get("additions"), deletions=pr.get("deletions"))
    else:
        out["action"] = p.get("action")
    return out


def fetch_hour(day: str, hour: int, repos: set[str], out_dir: Path) -> Path:
    out = Path(out_dir) / f"{day}-{hour}.jsonl.gz"
    if out.exists():
        return out
    url = f"https://data.gharchive.org/{day}-{hour}.json.gz"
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--hours", default="0-23")
    ap.add_argument("--repos-file", default=str(C.PROC_DIR / "devgpt_repos.txt"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if "-" in a.hours:
        lo, hi = map(int, a.hours.split("-"))
        hours = list(range(lo, hi + 1))
    else:
        hours = [int(h) for h in a.hours.split(",")]
    rf = Path(a.repos_file)
    if not rf.exists():
        sys.exit(f"Repo list missing: {rf}")
    repos = {line.strip() for line in rf.read_text(encoding="utf-8").splitlines() if line.strip()}
    RAW_GHA.mkdir(parents=True, exist_ok=True)
    jobs = []
    d, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    while d <= d1:
        jobs += [(d.isoformat(), h) for h in hours]
        d += timedelta(days=1)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch_hour, day, h, repos, RAW_GHA): (day, h) for day, h in jobs}
        for f in as_completed(futs):
            print("done", futs[f], "->", f.result())


if __name__ == "__main__":
    main()
