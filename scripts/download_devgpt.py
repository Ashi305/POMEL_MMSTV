"""Download DevGPT from Zenodo.  python scripts/download_devgpt.py [--record 8303722]
8303722 is the concept record (resolves to the latest version). You can also pass a specific version record id."""
import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmstv import config as C  # noqa: E402
from mmstv.data.devgpt import ensure_extracted  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="8303722")
    ap.add_argument("--list", action="store_true", help="only list files")
    a = ap.parse_args()
    meta = None
    for url in (f"https://zenodo.org/api/records/{a.record}/versions/latest", f"https://zenodo.org/api/records/{a.record}"):
        r = requests.get(url, timeout=60, allow_redirects=True)
        if r.ok and "files" in r.json():
            meta = r.json(); break
    if meta is None:
        sys.exit("Could not read the Zenodo record. Download manually from https://github.com/NAIST-SE/DevGPT "
                 f"and put the JSON files (or the zip) in {C.RAW_DEVGPT}")
    files = meta["files"]
    print("Record:", meta.get("id"), meta.get("metadata", {}).get("title"))
    for f in files:
        print(" -", f["key"], round(f.get("size", 0) / 1e6, 1), "MB")
    if a.list:
        return
    C.RAW_DEVGPT.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = C.RAW_DEVGPT / f["key"]
        if dest.exists():
            continue
        link = f["links"].get("self") or f["links"].get("download")
        print("downloading", f["key"])
        with requests.get(link, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as fo:
                for chunk in r.iter_content(1 << 20):
                    fo.write(chunk)
    ensure_extracted(C.RAW_DEVGPT)
    print("done ->", C.RAW_DEVGPT)


if __name__ == "__main__":
    main()
