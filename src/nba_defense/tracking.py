"""Load one converted game into dense per-frame arrays.

Only frames with the ball and exactly five players per team are kept ("valid frames").
Player order inside a frame: away players first, then home, each sorted by player_id.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import INTERIM_DIR

GAMES_DIR = INTERIM_DIR / "games"


@dataclass
class Game:
    game_id: int
    home: int
    away: int
    frames: pd.DataFrame      # valid frames only, all frame columns
    xy: np.ndarray            # (nf, 10, 2) player x, y
    pid: np.ndarray           # (nf, 10) player ids
    team: np.ndarray          # (nf, 10) team ids
    ball: np.ndarray          # (nf, 3) ball x, y, z
    events: pd.DataFrame      # events + play-by-play


def load_game(game_id: int | str, games_dir: Path = GAMES_DIR) -> Game:
    g = Path(games_dir) / f"{int(game_id):010d}"
    fr = pd.read_parquet(g / "frames.parquet")
    pl = pd.read_parquet(g / "players.parquet")
    ro = pd.read_parquet(g / "roster.parquet")
    ev = pd.read_parquet(g / "events.parquet")
    home = int(ro.loc[ro["side"] == "home", "team_id"].iat[0])
    away = int(ro.loc[ro["side"] == "visitor", "team_id"].iat[0])

    fr = fr[(fr["n_players"] == 10) & fr["has_ball"]]
    pl = pl[pl["frame_id"].isin(fr["frame_id"])]
    pl = pl.assign(is_home=(pl["team_id"] == home)).sort_values(["frame_id", "is_home", "player_id"])
    cnt = pl.groupby("frame_id")["is_home"].agg(["size", "sum"])
    good = cnt.index[(cnt["size"] == 10) & (cnt["sum"] == 5)]
    pl = pl[pl["frame_id"].isin(good)]
    fr = fr.set_index("frame_id").loc[good].reset_index()
    nf = len(fr)
    return Game(
        game_id=int(game_id), home=home, away=away, frames=fr,
        xy=pl[["x", "y"]].to_numpy(np.float64).reshape(nf, 10, 2),
        pid=pl["player_id"].to_numpy().reshape(nf, 10),
        team=pl["team_id"].to_numpy().reshape(nf, 10),
        ball=fr[["ball_x", "ball_y", "ball_z"]].to_numpy(np.float64),
        events=ev,
    )
