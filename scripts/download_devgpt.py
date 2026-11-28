"""Download public DevGPT dataset from Zenodo.

    python scripts/download_devgpt.py [--record 8303722]
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config as C  # noqa: E402

RAW_DEVGPT = C.DATA_DIR / "raw" / "devgpt"


def ensure_extracted(root: Path) -> None:
    for z in Path(root).rglob("*.zip"):
        marker = z.with_suffix(".extracted")
        if marker.exists():
            continue
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent / z.stem)
        marker.write_text("ok", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="8303722")
    ap.add_argument("--list", action="store_true", help="only list files")
    a = ap.parse_args()
    meta = None
    for url in (
        f"https://zenodo.org/api/records/{a.record}/versions/latest",
        f"https://zenodo.org/api/records/{a.record}",
    ):
        r = requests.get(url, timeout=60, allow_redirects=True)
        if r.ok and "files" in r.json():
            meta = r.json()
            break
    if meta is None:
        sys.exit(
            "Could not read Zenodo record. Download DevGPT manually from https://github.com/NAIST-SE/DevGPT "
            f"into {RAW_DEVGPT}"
        )
    files = meta["files"]
    print("Record:", meta.get("id"), meta.get("metadata", {}).get("title"))
    for f in files:
        print(" -", f["key"], round(f.get("size", 0) / 1e6, 1), "MB")
    if a.list:
        return
    RAW_DEVGPT.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = RAW_DEVGPT / f["key"]
        if dest.exists():
            continue
        link = f["links"].get("self") or f["links"].get("download")
        print("downloading", f["key"])
        with requests.get(link, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as fo:
                for chunk in r.iter_content(1 << 20):
                    fo.write(chunk)
    ensure_extracted(RAW_DEVGPT)
    print("done ->", RAW_DEVGPT)


if __name__ == "__main__":
    main()
