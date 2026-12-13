#!/usr/bin/env python3
"""Export the play-by-play events of one or more games to a small CSV, for fetch_video_clips.py.

The CSV carries everything needed to request a clip and to link it back to our data:
game_id, event_id (= SportVU eventId = PBP EVENTNUM = GameEventID), period, clock, event type,
description, players, and the half-court possession that the event ends (poss_id, -1 if none).

Usage (on the VM, from the code folder):
  uv run python scripts/export_game_events.py 0021500002 0021500348 # writes to data/video_inputs/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nba_defense.config import DATA_DIR, INTERIM_DIR, PROCESSED_DIR

COLS = ["game_id", "event_id", "period", "pbp_clock_s", "clock_hi", "clock_lo",
        "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PLAYER1_ID", "PLAYER1_TEAM_ID",
        "PLAYER2_ID", "PLAYER3_ID", "SCORE", "pbp_matched"]


def export(game_id: str, out_dir: Path) -> Path:
    ev = pd.read_parquet(INTERIM_DIR / "games" / game_id / "events.parquet")
    desc = ev[["HOMEDESCRIPTION", "NEUTRALDESCRIPTION", "VISITORDESCRIPTION"]].astype(object).fillna("")
    ev["description"] = desc.apply(lambda r: " | ".join(x for x in r if x), axis=1)

    poss_file = PROCESSED_DIR / "possessions_all.parquet"
    if poss_file.exists():
        p = pd.read_parquet(poss_file, columns=["game_id", "poss_id", "outcome_event", "outcome", "offense"])
        p = p[(p["game_id"] == int(game_id)) & (p["outcome_event"] >= 0)]
        p = p.rename(columns={"outcome_event": "event_id", "outcome": "poss_outcome", "offense": "poss_offense"})
        ev = ev.merge(p.drop(columns="game_id"), on="event_id", how="left")
    else:
        ev["poss_id"], ev["poss_outcome"], ev["poss_offense"] = -1, "", -1
    ev["poss_id"] = ev["poss_id"].fillna(-1).astype(int)

    cols = [c for c in COLS if c in ev.columns] + ["description", "poss_id", "poss_outcome", "poss_offense"]
    out = out_dir / f"events_{game_id}.csv"
    ev.loc[ev["pbp_matched"].fillna(False).astype(bool), cols].to_csv(out, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game_ids", nargs="+", help="10-digit game ids, e.g. 0021500002")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "video_inputs")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for g in a.game_ids:
        out = export(g.zfill(10), a.out_dir)
        n = sum(1 for _ in open(out)) - 1
        print(f"{g}: {n} events -> {out}")


if __name__ == "__main__":
    main()
