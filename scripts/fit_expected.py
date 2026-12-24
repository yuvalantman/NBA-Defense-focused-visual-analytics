"""Fit the expected-position weights on October-December games, given Franks' matchups; test on January.

The matchup probabilities p_tjk come from the Franks HMM (run_matchups.py) and stay fixed. The weights are
one weighted least-squares problem per situation (the M-step in expected.py), so the fit is a single exact step.
Settled play only: from 3 s after all ten players are in the half court, without the 3 s after a shot.
Score: mean over moments of sum_j log sum_k p_tjk N(D_tj | mu_tk, sigma_s^2), same p for every version.
Writes data/processed/expected/expected_model.json.
Usage: uv run python scripts/fit_expected.py [--train-every 2] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nba_defense.config import PROCESSED_DIR as P
from nba_defense.expected import N_SIT, SITUATION_NAMES, canonical_s, log_emission_s, situations, solve, SitParams
from nba_defense.possessions import HOOP_RIGHT, after_shot, normalise
from nba_defense.tracking import load_game

SETTLE_FRAMES = 75
VERSIONS = dict(franks=("franks", True), handler_split=("onoff", False), zones=("zones", False), full=("full", False))
PC = [f"p_{j}{k}" for j in range(5) for k in range(5)]
RHO = json.loads((P / "matchups/fit_summary.json").read_text())["rho"]


def settled(gid):
    """O, D, B, handler slot (last handler while the ball is in the air), p for every settled moment."""
    g = load_game(gid); fid = g.frames["frame_id"].to_numpy(); m = pd.read_parquet(P / f"matchups/games/{gid}.parquet")
    ps = pd.read_parquet(P / f"possessions/{gid}/possessions.parquet").set_index("poss_id")
    lab = pd.read_parquet(P / f"possessions/{gid}/frame_labels.parquet", columns=["handler_id"])["handler_id"].to_numpy(); R = []
    sh = pd.read_parquet(P / f"tables/shots/{gid}.parquet", columns=["poss_id", "release_frame"]).dropna(); rel = {int(k): v.to_numpy() for k, v in sh.groupby("poss_id")["release_frame"]}
    for (pid, _), d in m.groupby(["poss_id", "seg"]):
        r = ps.loc[pid]; ix = np.searchsorted(fid, d["frame_id"])
        xy, b = normalise(g.xy[ix], g.ball[ix], np.full(len(ix), not r["attacks_right"]))
        off = g.team[ix[0]] == r["offense"]; hm = lab[ix][:, None] == g.pid[ix[0]][off]
        h = pd.Series(np.where(hm.any(1), hm.argmax(1), np.nan)).ffill().to_numpy()
        k = ~np.isnan(h) & (d["frame_id"].to_numpy() - r["frame_start"] >= SETTLE_FRAMES) & ~after_shot(d["frame_id"].to_numpy(), rel.get(int(pid), []), hm.any(1))
        if k.any():
            R.append((xy[k][:, off], xy[k][:, ~off], b[k, :2], h[k].astype(int), d[PC].to_numpy(float).reshape(-1, 5, 5)[k]))
    return [np.concatenate(x) for x in zip(*R)]


def stats(a):
    gid, schemes = a; O, D, B, h, p = settled(gid); out = {}
    x1 = (O - HOOP_RIGHT)[:, None]; x2 = (B - HOOP_RIGHT)[:, None, None]; y = (D - HOOP_RIGHT)[:, :, None]
    T = [(x1 * x1).sum(-1), (x1 * x2).sum(-1), (x2 * x2).sum(-1), (x1 * y).sum(-1), (x2 * y).sum(-1), (y * y).sum(-1), 1.0]
    for s in schemes:
        idx = np.broadcast_to(situations(O, B, h, s)[:, None], p.shape).ravel()
        out[s] = np.stack([np.bincount(idx, (p * t).ravel(), N_SIT[s]) for t in T], 1)
    return out, len(O)


def score(a):
    gid, models = a; O, D, B, h, p = settled(gid); r = {}
    for n, m in models.items():
        s = situations(O, B, h, m.scheme); r[n] = np.log((p * np.exp(log_emission_s(O, B, D, s, m))).sum(-1) + 1e-300).sum()
        r[n + "_ft"] = np.linalg.norm(D - np.einsum("njk,nkc->njc", p, canonical_s(O, B, s, m)), axis=-1).mean(1).sum()
    return r, len(O)


def fit_fixed(gids, versions, ex):
    q = list(ex.map(stats, [(g, sorted({v[0] for v in versions.values()})) for g in gids]))
    return {n: solve(sum(x[0][s] for x in q), RHO, 1 - RHO, s, one) for n, (s, one) in versions.items()}, sum(x[1] for x in q)


def evaluate(gids, models, ex):
    q = list(ex.map(score, [(g, models) for g in gids])); n = sum(x[1] for x in q)
    return {k: round(float(sum(x[0][k] for x in q) / n), 4) for k in q[0][0]}, n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train-every", type=int, default=2); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); t = time.time()
    date = pd.read_parquet(P / "tables/shots_all.parquet").groupby("game_id")["game_date"].first(); f = lambda x: [f"{g:010d}" for g in x]
    tr, te = f(date.index[date < "20160101"][:: a.train_every]), f(date.index[date >= "20160101"])
    on, dec = f(date.index[date < "20151201"][::3]), f(date.index[(date >= "20151201") & (date < "20160101")][1::3])
    with ProcessPoolExecutor(a.workers) as ex:
        M, n = fit_fixed(tr, VERSIONS, ex); jan, nj = evaluate(te[::2], M, ex)
        M0, _ = fit_fixed(on, VERSIONS, ex); d0, nd = evaluate(dec, M0, ex)
    p = M["full"]; (P / "expected").mkdir(exist_ok=True)
    p.save(P / "expected/expected_model.json", situations=SITUATION_NAMES, matchups="Franks HMM, fixed", train_games=len(tr), train_moments=n,
           january=jan, january_games=len(te[::2]), january_moments=nj, fitted_oct_nov_scored_december=d0, december_moments=nd, settle_seconds=3)
    print("January", jan, nj); print("Oct-Nov fit, December", d0, nd)
    for s, g, v in zip(SITUATION_NAMES, p.gamma, p.sigma2):
        print(f"{s:42s} man {g[0]:.2f} ball {g[1]:.2f} hoop {g[2]:.2f} spread {np.sqrt(v):.2f} ft")
    print("franks refit", M["franks"].gamma.round(3).tolist(), "moments", n, "seconds", round(time.time() - t))


if __name__ == "__main__":
    main()
