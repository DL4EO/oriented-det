#!/usr/bin/env python3
"""Copy or download the DOTA v1.0 test PNGs used in this folder.

Official DOTA does not publish these files on their own. This script copies
from a local DOTA checkout when one is present, or downloads the public sample
copy at https://huggingface.co/datasets/dl4eo/dota-test-samples.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

NAMES = ("P1402.png", "P1400.png", "P2774.png", "P0059.png")
HERE = Path(__file__).resolve().parent
DEFAULT_LOCAL = Path("/path/to/data/DOTA-v1.0/test/images")
DEFAULT_URL = "https://huggingface.co/datasets/dl4eo/dota-test-samples/resolve/main"


def local_dir(explicit: str | None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("DOTA_TEST_IMAGES"):
        candidates.append(Path(os.environ["DOTA_TEST_IMAGES"]))
    if os.environ.get("DOTA_ROOT"):
        candidates.append(Path(os.environ["DOTA_ROOT"]) / "test" / "images")
    candidates.append(DEFAULT_LOCAL)
    for path in candidates:
        if path.is_dir() and any((path / name).is_file() for name in NAMES):
            return path
    return None


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "oriented-det-dota-test-fetch"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", help="Local DOTA test/images directory")
    parser.add_argument(
        "--url",
        help="Base URL that serves the PNGs, for example https://host/dota-test",
    )
    parser.add_argument("--dest", type=Path, default=HERE)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)

    url_base = (args.url or os.environ.get("DOTA_TEST_URL") or DEFAULT_URL).rstrip("/")
    source = local_dir(args.source)
    missing: list[str] = []
    for name in NAMES:
        dest = args.dest / name
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"have {dest}")
            continue
        src = (source / name) if source else None
        if src is not None and src.is_file():
            shutil.copy2(src, dest)
            print(f"copied {src} -> {dest}")
            continue
        if url_base:
            url = f"{url_base}/{name}"
            print(f"downloading {url}")
            try:
                download(url, dest)
            except Exception as exc:
                print(f"failed {url}: {exc}", file=sys.stderr)
                missing.append(name)
            else:
                print(f"saved {dest}")
            continue
        missing.append(name)

    if not missing:
        return 0
    print(
        "Could not fetch: "
        + ", ".join(missing)
        + ".\n"
        "DOTA does not publish these PNGs at their own URLs. This script\n"
        "downloads the oriented-det sample copy when no local checkout is found:\n"
        f"  {DEFAULT_URL}/<name>\n"
        "Or point it at a local checkout:\n"
        "  python demo/dota_test/fetch_images.py --from /path/to/DOTA-v1.0/test/images",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
