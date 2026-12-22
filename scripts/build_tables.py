"""Build the shots, passes and ball-access tables for every game (see nba_defense/tables.py).

Writes data/processed/tables/{shots,passes,access}/<game_id>.parquet,
data/processed/tables/{shots,passes}_all.parquet and data/qa/tables_log.csv.
Usage: uv run python scripts/build_tables.py --workers 6 [--limit N]
"""
from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nba_defense.config import PROCESSED_DIR, QA_DIR
from nba_defense.tables import build_passes_access, build_shots
from nba_defense.tracking import load_game

POSS = PROCESSED_DIR / "possessions"
MATCH = PROCESSED_DIR / "matchups" / "games"
OUT = PROCESSED_DIR / "tables"
SC_DIR = PROCESSED_DIR.parent / "raw" / "nba_api" / "raw" / "shotchart" / "2015-16"


def load_shotchart() -> pd.DataFrame:
    parts = []
    for f in sorted(SC_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        rs = (d.get("response") or d)["resultSets"][0]
        parts.append(pd.DataFrame(rs["rowSet"], columns=rs["headers"]))
    sc = pd.concat(parts, ignore_index=True)
    sc["GAME_ID"] = sc["GAME_ID"].astype(int)
    return sc


def work(args) -> dict:
    gid, sc = args
    try:
        g = load_game(gid)
        labels = pd.read_parquet(POSS / gid / "frame_labels.parquet")
        poss = pd.read_parquet(POSS / gid / "possessions.parquet")
        direc = pd.read_parquet(POSS / gid / "direction.parquet")
        mp = MATCH / f"{gid}.parquet"
        match = pd.read_parquet(mp) if mp.exists() else None
        shots = build_shots(g, labels, direc, sc, match)
        passes, access = build_passes_access(g, labels, poss, shots)
        for name, df in (("shots", shots), ("passes", passes), ("access", access)):
            (OUT / name).mkdir(parents=True, exist_ok=True)
            df.to_parquet(OUT / name / f"{gid}.parquet", index=False, compression="zstd")
        rel = shots[shots["release_method"] != "none"] if len(shots) else shots
        return dict(game_id=int(gid), status="ok", shots=len(shots),
                    shots_in_chart=int(shots["sc_found"].sum()) if len(shots) else 0,
                    shots_released=len(rel),
                    release_rim=int((shots["release_method"] == "rim").sum()) if len(shots) else 0,
                    shots_halfcourt=int((rel["poss_id"] >= 0).sum()) if len(rel) else 0,
                    passes=len(passes), access_rows=len(access),
                    access_samples=int(access["frame_id"].nunique()) if len(access) else 0)
    except Exception as e:
        return dict(game_id=int(gid), status="failed", message=f"{type(e).__name__}: {e}",
                    tb=traceback.format_exc(limit=4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    sc = load_shotchart()
    gids = sorted(x.name for x in POSS.iterdir())
    if a.limit:
        gids = gids[: a.limit]
    args = [(g, sc[sc["GAME_ID"] == int(g)]) for g in gids]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(work, args, chunksize=1))
    log = pd.DataFrame(rows)
    log.to_csv(QA_DIR / "tables_log.csv", index=False)
    print(log["status"].value_counts().to_dict())
    if (log["status"] == "failed").any():
        print(log.loc[log["status"] == "failed", ["game_id", "message", "tb"]].head(5).to_string())
    ok = log[log["status"] == "ok"]
    print(ok.drop(columns=["status", "game_id"]).sum(numeric_only=True).to_string())
    for name in ("shots", "passes"):
        fs = [OUT / name / f"{g}.parquet" for g in ok["game_id"].astype(str).str.zfill(10)]
        dfs = [pd.read_parquet(f) for f in fs if f.exists()]
        dfs = [d for d in dfs if len(d)]
        if dfs:
            pd.concat(dfs, ignore_index=True).to_parquet(OUT / f"{name}_all.parquet", index=False)


if __name__ == "__main__":
    main()
