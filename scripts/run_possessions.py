"""Segment every converted game into half-court possessions.

Writes data/processed/possessions/<game_id>/{possessions,frame_labels,direction}.parquet
and data/qa/possessions_log.csv (one row per game).
Usage: uv run python scripts/run_possessions.py --workers 6 [--limit N]
"""
from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from nba_defense.config import PROCESSED_DIR, QA_DIR
from nba_defense.possessions import segment_game
from nba_defense.tracking import GAMES_DIR, load_game

OUT = PROCESSED_DIR / "possessions"


def work(gid: str) -> dict:
    try:
        poss, labels, direc, qa = segment_game(load_game(gid))
        d = OUT / gid
        d.mkdir(parents=True, exist_ok=True)
        poss.to_parquet(d / "possessions.parquet", index=False)
        labels.to_parquet(d / "frame_labels.parquet", index=False, compression="zstd")
        direc.to_parquet(d / "direction.parquet", index=False)
        return dict(status="ok", **qa)
    except Exception as e:
        return dict(game_id=int(gid), status="failed", message=f"{type(e).__name__}: {e}",
                    tb=traceback.format_exc(limit=3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    gids = sorted(p.name for p in GAMES_DIR.iterdir()
                  if (p / "qa.json").exists() and json.loads((p / "qa.json").read_text())["n_frames"] > 0)
    if a.limit:
        gids = gids[: a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(work, gids, chunksize=2))
    log = pd.DataFrame(rows)
    log.to_csv(QA_DIR / "possessions_log.csv", index=False)
    ok = log[log["status"] == "ok"]
    print(log["status"].value_counts().to_dict())
    if (log["status"] == "failed").any():
        print(log.loc[log["status"] == "failed", ["game_id", "message"]].head().to_string())
    s = ok.drop(columns=["status", "game_id"]).select_dtypes("number").sum()
    print(s.to_string())
    for c in ("dir_opposite_ok", "dir_halftime_switch_ok"):
        print(c, ok[c].mean())
    print("min vote share", ok["dir_min_vote_share"].min(), "median", ok["dir_min_vote_share"].median())


if __name__ == "__main__":
    main()
