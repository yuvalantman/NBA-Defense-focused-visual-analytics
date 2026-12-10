"""Season-level EDA over all converted games (read-only on interim data).

Writes to <data>/qa/eda/: summary.json, hists.npz, sample.parquet, per_game.csv, event_types.csv
Usage: uv run python scripts/eda_season.py --workers 6
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nba_defense.config import INTERIM_DIR, QA_DIR

GAMES = INTERIM_DIR / "games"
OUT = QA_DIR / "eda"
HOOPS = np.array([[5.25, 25.0], [88.75, 25.0]])
B_DT = np.arange(0, 205, 5)            # ms
B_SPEED = np.arange(0, 41, 0.5)        # ft/s
B_DIST = np.arange(0, 61, 0.5)         # ft
B_SHOT = np.arange(0, 24.5, 0.5)       # s
B_X, B_Y = np.arange(-5, 100, 1.0), np.arange(-5, 56, 1.0)
SAMPLE_FRAMES = 300
RNG_SEED = 7


def one_game(gdir: str) -> dict:
    g = Path(gdir)
    fr = pd.read_parquet(g / "frames.parquet")
    pl = pd.read_parquet(g / "players.parquet")
    ev = pd.read_parquet(g / "events.parquet")
    ro = pd.read_parquet(g / "roster.parquet")
    gid = int(fr["game_id"].iat[0])
    home = ro.loc[ro["side"] == "home", "team_id"].iat[0]

    dt = fr["dt_ms"].to_numpy()
    live_step = (dt >= 20) & (dt <= 100)
    out = dict(game_id=gid)
    out["h_dt"] = np.histogram(np.clip(dt[~np.isnan(dt)], 0, 200), B_DT)[0]
    sc = fr["shot_clock"].to_numpy()
    out["n_shot_null"] = int(np.isnan(sc).sum())
    out["h_shot"] = np.histogram(sc[~np.isnan(sc)], B_SHOT)[0]
    out["live_minutes"] = float(dt[live_step].sum() / 60000)

    # speeds (per player, consecutive frames with a normal time step)
    pl = pl.sort_values(["player_id", "frame_id"]).reset_index(drop=True)
    same = (pl["player_id"].diff() == 0) & (pl["frame_id"].diff() == 1)
    step_ms = dt[pl["frame_id"].to_numpy()]
    ok = same.to_numpy() & (step_ms >= 20) & (step_ms <= 100)
    d = np.hypot(pl["x"].diff().to_numpy(), pl["y"].diff().to_numpy())
    speed = np.where(ok, d / (step_ms / 1000.0), np.nan)
    pl["speed"] = speed
    sp = speed[~np.isnan(speed)]
    out["h_speed"] = np.histogram(np.clip(sp, 0, 40), B_SPEED)[0]
    out["n_speed"] = int(sp.size)
    out["n_speed_gt30"] = int((sp > 30).sum())

    # valid 5v5 frames with ball
    fr_ok = fr[(fr["n_players"] == 10) & fr["has_ball"]]
    pv = pl[pl["frame_id"].isin(fr_ok["frame_id"])]
    pv = pv.assign(is_home=(pv["team_id"] == home)).sort_values(["frame_id", "is_home"])
    cnt = pv.groupby("frame_id")["is_home"].agg(["size", "sum"])
    good = cnt.index[(cnt["size"] == 10) & (cnt["sum"] == 5)]
    pv = pv[pv["frame_id"].isin(good)]
    nf = len(good)
    out["n_frames_valid"] = int(nf)
    xy = pv[["x", "y"]].to_numpy().reshape(nf, 10, 2)
    away, homep = xy[:, :5], xy[:, 5:]
    dmat = np.linalg.norm(away[:, :, None, :] - homep[:, None, :, :], axis=-1)  # nf,5,5
    nn = np.concatenate([dmat.min(axis=2), dmat.min(axis=1)], axis=1)  # away then home
    fr_idx = fr_ok.set_index("frame_id").loc[good]
    ball = fr_idx[["ball_x", "ball_y"]].to_numpy()
    dball = np.linalg.norm(xy - ball[:, None, :], axis=-1)
    order_nn = np.concatenate([nn[:, :5], nn[:, 5:]], axis=1)  # aligns with xy order (away, home)
    out["h_nn"] = np.histogram(np.clip(order_nn.ravel(), 0, 60), B_DIST)[0]
    out["n_nn_zero"] = int((order_nn < 0.01).sum())
    out["n_nn_gt40"] = int((order_nn > 40).sum())
    out["h_dball"] = np.histogram(np.clip(dball.ravel(), 0, 60), B_DIST)[0]
    # all ten players in one half (proxy for set half-court play)
    one_half = (xy[:, :, 0] < 47).all(1) | (xy[:, :, 0] > 47).all(1)
    out["n_one_half"] = int(one_half.sum())
    # occupancy
    out["occ_home"] = np.histogram2d(homep[..., 0].ravel(), homep[..., 1].ravel(), [B_X, B_Y])[0]
    out["occ_away"] = np.histogram2d(away[..., 0].ravel(), away[..., 1].ravel(), [B_X, B_Y])[0]
    out["occ_ball"] = np.histogram2d(ball[:, 0], ball[:, 1], [B_X, B_Y])[0]
    bz = fr_idx["ball_z"].to_numpy()
    out["ball_z_gt10"] = int((bz > 10).sum())
    # ball-handler candidate: nearest player within 3 ft of ball (ball below 10 ft)
    near = dball.min(1)
    out["n_handler_cand"] = int(((near <= 3) & (bz <= 10)).sum())

    # sample of frames for correlations
    rng = np.random.default_rng(RNG_SEED + gid % 1000)
    k = min(SAMPLE_FRAMES, nf)
    si = rng.choice(nf, k, replace=False)
    spd = pv["speed"].to_numpy().reshape(nf, 10)
    dhoop = np.minimum(np.linalg.norm(xy - HOOPS[0], axis=-1), np.linalg.norm(xy - HOOPS[1], axis=-1))
    sc_v = fr_idx["shot_clock"].to_numpy()
    out["sample"] = pd.DataFrame(dict(
        game_id=gid,
        frame_id=np.repeat(np.asarray(good)[si], 10),
        speed=spd[si].ravel(),
        dist_to_ball=dball[si].ravel(),
        nearest_opp=order_nn[si].ravel(),
        dist_to_hoop=dhoop[si].ravel(),
        shot_clock=np.repeat(sc_v[si], 10),
        ball_z=np.repeat(bz[si], 10),
        one_half=np.repeat(one_half[si], 10),
    ))
    out["event_types"] = ev["EVENTMSGTYPE"].value_counts(dropna=False).to_dict()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(str(p) for p in GAMES.iterdir() if (p / "qa.json").exists()
                  and json.loads((p / "qa.json").read_text())["n_frames"] > 0)
    if a.limit:
        dirs = dirs[: a.limit]
    hkeys = ["h_dt", "h_shot", "h_speed", "h_nn", "h_dball", "occ_home", "occ_away", "occ_ball"]
    agg = {k: None for k in hkeys}
    per_game, samples, evt = [], [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one_game, dirs, chunksize=2)):
            for k in hkeys:
                agg[k] = r[k] if agg[k] is None else agg[k] + r[k]
            samples.append(r.pop("sample"))
            for t, c in r.pop("event_types").items():
                evt[t] = evt.get(t, 0) + c
            per_game.append({k: v for k, v in r.items() if k not in hkeys})
            if i % 50 == 0:
                print(i, flush=True)
    np.savez_compressed(OUT / "hists.npz", **agg, B_DT=B_DT, B_SPEED=B_SPEED, B_DIST=B_DIST,
                        B_SHOT=B_SHOT, B_X=B_X, B_Y=B_Y)
    pg = pd.DataFrame(per_game)
    pg.to_csv(OUT / "per_game.csv", index=False)
    pd.concat(samples).to_parquet(OUT / "sample.parquet", index=False)
    pd.Series(evt).rename_axis("EVENTMSGTYPE").rename("n").to_csv(OUT / "event_types.csv")
    qa = pd.DataFrame([json.loads((Path(d) / "qa.json").read_text()) for d in dirs])
    qa.to_csv(OUT / "qa_all_games.csv", index=False)
    summ = {c: int(pg[c].sum()) for c in pg.columns if c.startswith("n_") or c == "ball_z_gt10"}
    summ.update({f"qa_{c}": float(qa[c].sum()) for c in qa.columns if c.startswith("n_")})
    summ["games"] = len(dirs)
    summ["live_minutes_median"] = float(pg["live_minutes"].median())
    summ["live_minutes_total"] = float(pg["live_minutes"].sum())
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
