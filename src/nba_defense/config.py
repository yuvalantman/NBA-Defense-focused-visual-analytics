"""Project paths. The data folder lives next to the repo, outside Git.

Override with the NBA_DATA_DIR environment variable.
Default: <project root>/data, where <project root> is the parent of the repo folder.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../nba_project/code
DATA_DIR = Path(os.environ.get("NBA_DATA_DIR", REPO_ROOT.parent / "data")).resolve()

RAW_DIR = DATA_DIR / "raw"
ARCHIVE_DIR = RAW_DIR / "archives"   # one .7z per game, kept as downloaded
PBP_DIR = RAW_DIR / "pbp"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
QA_DIR = DATA_DIR / "qa"


def ensure_dirs() -> None:
    for d in (ARCHIVE_DIR, PBP_DIR, INTERIM_DIR, PROCESSED_DIR, QA_DIR):
        d.mkdir(parents=True, exist_ok=True)
