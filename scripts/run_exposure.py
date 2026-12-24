"""Exposure for every 5 Hz moment of every half-court possession.

Uses matchups/games (Franks' matchup probabilities), expected/expected_model.json (weights, spreads)
and threat/ (access trees, shot value).
Writes data/processed/exposure/<game_id>.parquet and data/qa/exposure_log.csv.
Usage: uv run python scripts/run_exposure.py --workers 7 [--every N]
"""
from __future__ import annotations

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nba_defense.config import PROCESSED_DIR as P, QA_DIR
from nba_defense.expected import SitParams
from nba_defense.exposure import game_exposure
from nba_defense.threat import ThreatModel

_M = {}


def work(gid):
    try:
        if not _M:
            _M.update(p=SitParams.load(P / "expected/expected_model.json"), t=ThreatModel.load(P / "threat"))
        t = time.time(); d = game_exposure(gid, _M["p"], _M["t"]); d.to_parquet(P / f"exposure/{gid}.parquet", index=False, compression="zstd")
        old = pd.read_parquet(P / f"matchups/games/{gid}.parquet", columns=["poss_id", "seg", "frame_id"] + [f"hmm_{j}" for j in range(5)])
        q = d.merge(old, on=["poss_id", "seg", "frame_id"]); s = q[(q.t >= 3) & q.live]
        new = np.stack([q[[f"p_{j}{k}" for k in range(5)]].to_numpy().argmax(1) for j in range(5)], 1)
        return dict(game_id=int(gid), status="ok", frames=len(d), rows_lost=len(old) - len(d), live=d.live.mean(), nan_E=d.E_team.isna().mean(),
                    same_matchup=float((new == q[[f"hmm_{j}" for j in range(5)]].to_numpy()).mean()), settled_frames=len(s), settled_sum=s.E_team.sum(),
                    settled_pos=(s.E_team > 0).sum(), A_sum_err=float(abs(d.loc[d.live, [f"A_{k}" for k in range(5)]].sum(axis=1) - 1).max()), secs=time.time() - t)
    except Exception as e:
        return dict(game_id=int(gid), status="failed", message=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=4))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=7); ap.add_argument("--every", type=int, default=1); a = ap.parse_args()
    (P / "exposure").mkdir(exist_ok=True); t = time.time()
    g = sorted(f.stem for f in (P / "matchups/games").glob("*.parquet"))[:: a.every]
    with ProcessPoolExecutor(a.workers) as ex:
        L = pd.DataFrame(ex.map(work, g))
    print(L.status.value_counts().to_dict(), "seconds", round(time.time() - t))
    if (L.status == "failed").any():
        print(L.loc[L.status == "failed", ["game_id", "message", "tb"]].head(3).to_string())
    k = L[L.status == "ok"]
    if len(k):
        print("frames", k.frames.sum(), "lost", k.rows_lost.sum(), "| settled mean E", round(k.settled_sum.sum() / k.settled_frames.sum(), 4), "share > 0", round(k.settled_pos.sum() / k.settled_frames.sum(), 3),
              "| matchups equal Franks", round(np.average(k.same_matchup, weights=k.frames), 4), "| live", round(k.live.mean(), 3), "no E", round(k.nan_E.mean(), 3), "max |sum A - 1|", k.A_sum_err.max(), "| s/game", round(k.secs.mean(), 1))
    if a.every == 1:
        L.to_csv(QA_DIR / "exposure_log.csv", index=False)


if __name__ == "__main__":
    main()
