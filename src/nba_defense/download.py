"""Download the raw SportVU 2015-16 game archives (one .7z per game) and the
play-by-play CSV. Resumable: finished files are skipped, partial files are redone.

Every archive is checked against the git blob SHA-1 that GitHub reports for it,
so a corrupted or truncated download is detected.

Usage (from the repo root):
    uv run python -m nba_defense.download --limit 2     # test with 2 games
    uv run python -m nba_defense.download               # all games
    uv run python -m nba_defense.download --verify      # re-check files on disk
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm

from .config import ARCHIVE_DIR, PBP_DIR, QA_DIR, RAW_DIR, ensure_dirs

LISTING_API = (
    "https://api.github.com/repos/linouk23/NBA-Player-Movements/contents/"
    "data/2016.NBA.Raw.SportVU.Game.Logs"
)
PBP_URL = (
    "https://github.com/sumitrodatta/nba-alt-awards/raw/main/"
    "Historical/PBP%20Data/2015-16_pbp.csv"
)
HEADERS = {"User-Agent": "nba-defense-research"}
CHUNK = 1 << 20
RETRIES = 4
LOG_FIELDS = ["utc_time", "name", "status", "bytes", "seconds", "message"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_blob_sha1(path: Path) -> str:
    """SHA-1 the way git computes it for a file: sha1(b'blob <size>\\0' + data)."""
    size = path.stat().st_size
    h = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path: Path, item: dict) -> bool:
    return (
        path.exists()
        and path.stat().st_size == item["size"]
        and git_blob_sha1(path) == item["sha"]
    )


def get_listing(refresh: bool) -> list[dict]:
    """Archive list from GitHub, cached so runs are reproducible."""
    cache = RAW_DIR / "listing.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())["items"]
    r = requests.get(LISTING_API, headers=HEADERS, timeout=60)
    r.raise_for_status()
    items = [
        {k: x[k] for k in ("name", "size", "sha", "download_url")}
        for x in r.json()
        if x["type"] == "file" and x["name"].endswith(".7z")
    ]
    items.sort(key=lambda x: x["name"])
    cache.write_text(json.dumps({"fetched_utc": now(), "source": LISTING_API, "items": items}, indent=1))
    return items


def fetch(url: str, dest: Path) -> int:
    """Stream url to dest via a .part file; return bytes written."""
    part = dest.with_name(dest.name + ".part")
    n = 0
    with requests.get(url, headers=HEADERS, stream=True, timeout=(15, 120)) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for block in r.iter_content(CHUNK):
                f.write(block)
                n += len(block)
    part.replace(dest)
    return n


def download_archive(item: dict) -> tuple[str, int, str]:
    dest = ARCHIVE_DIR / item["name"]
    if is_valid(dest, item):
        return "skipped", item["size"], ""
    msg = ""
    for attempt in range(1, RETRIES + 1):
        try:
            n = fetch(item["download_url"], dest)
            if is_valid(dest, item):
                return "downloaded", n, ""
            msg = "checksum or size mismatch"
        except Exception as e:  # network errors, HTTP errors
            msg = f"{type(e).__name__}: {e}"
        dest.unlink(missing_ok=True)
        time.sleep(2 ** attempt)
    return "failed", 0, msg


def download_pbp() -> tuple[str, int, str]:
    dest = PBP_DIR / "2015-16_pbp.csv"
    if dest.exists() and dest.stat().st_size > 0:
        return "skipped", dest.stat().st_size, ""
    msg = ""
    for attempt in range(1, RETRIES + 1):
        try:
            return "downloaded", fetch(PBP_URL, dest), ""
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    return "failed", 0, msg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="only the first N archives (for testing)")
    ap.add_argument("--verify", action="store_true", help="re-check files on disk, download nothing")
    ap.add_argument("--refresh-listing", action="store_true", help="re-fetch the archive list from GitHub")
    ap.add_argument("--skip-pbp", action="store_true", help="do not download the play-by-play CSV")
    args = ap.parse_args()

    ensure_dirs()
    items = get_listing(args.refresh_listing)
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} archives, {sum(i['size'] for i in items) / 1e9:.2f} GB (compressed)")

    log_path = QA_DIR / "download_log.csv"
    new_log = not log_path.exists()
    counts: dict[str, int] = {}
    with log_path.open("a", newline="") as lf:
        log = csv.DictWriter(lf, fieldnames=LOG_FIELDS)
        if new_log:
            log.writeheader()

        def record(name: str, status: str, nbytes: int, secs: float, msg: str) -> None:
            counts[status] = counts.get(status, 0) + 1
            log.writerow(dict(utc_time=now(), name=name, status=status, bytes=nbytes, seconds=round(secs, 1), message=msg))
            lf.flush()

        if not args.verify and not args.skip_pbp:
            t = time.time()
            status, nbytes, msg = download_pbp()
            record("2015-16_pbp.csv", status, nbytes, time.time() - t, msg)
            print(f"play-by-play: {status} {msg}")

        for item in tqdm(items, unit="game"):
            t = time.time()
            if args.verify:
                ok = is_valid(ARCHIVE_DIR / item["name"], item)
                record(item["name"], "ok" if ok else "BAD_OR_MISSING", item["size"] if ok else 0, time.time() - t, "")
            else:
                status, nbytes, msg = download_archive(item)
                record(item["name"], status, nbytes, time.time() - t, msg)

    print("summary:", counts)
    return 1 if counts.get("failed") or counts.get("BAD_OR_MISSING") else 0


if __name__ == "__main__":
    raise SystemExit(main())
