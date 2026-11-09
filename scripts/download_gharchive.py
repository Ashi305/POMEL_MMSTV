"""Stream GH Archive hours and keep only events for repos that appear in DevGPT.

Run AFTER:  python run_pipeline.py --steps build   (it writes data/processed/devgpt_repos.txt)
Example:    python scripts/download_gharchive.py --start 2023-08-01 --end 2023-08-03
Each hourly dump is ~100-300 MB compressed and is streamed (not stored). 3 full days = 72 files.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmstv import config as C  # noqa: E402
from mmstv.data.gharchive import download_range  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--hours", default="0-23", help="e.g. 0-23 or 0,6,12,18")
    ap.add_argument("--repos-file", default=str(C.PROC / "devgpt_repos.txt"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if "-" in a.hours:
        lo, hi = map(int, a.hours.split("-")); hours = list(range(lo, hi + 1))
    else:
        hours = [int(h) for h in a.hours.split(",")]
    rf = Path(a.repos_file)
    if not rf.exists():
        sys.exit("Repo list missing. Run: python run_pipeline.py --steps build")
    repos = {l.strip() for l in rf.read_text().splitlines() if l.strip()}
    print(f"{len(repos)} DevGPT repos; {len(hours)} hours/day")
    download_range(a.start, a.end, hours, repos, C.RAW_GHA, a.workers)


if __name__ == "__main__":
    main()
