"""Does exposure say something about what happens next? January games only (not used in any fit).

A. Shots: points of the shot, explained by T_ep (threat of the situation) and E_team, `lead` s before release.
B. Moments (1 per second, settled play): points from a shot in the next 3 s (0 if no shot), same regressors.
C. The same with Franks' single weights, on a subset of games.
D. Average course of exposure before open and contested catch-and-shoot shots.
Writes data/processed/exposure_check.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nba_defense.config import PROCESSED_DIR as P
from nba_defense.expected import SitParams
from nba_defense.exposure import game_exposure
from nba_defense.threat import ThreatModel

TK = [f"T_ep_{k}" for k in range(5)]


def moments(d, sh):
    """Attach the next shot of the same possession to every moment."""
    d = d.dropna(subset=["E_team"]).copy(); d["T0"] = d[TK].sum(axis=1)
    s = sh[["poss_id", "release_frame", "pts", "shooter_id", "shot_kind", "closest_def_dist"]].dropna(subset=["poss_id", "release_frame"]).copy()
    s["poss_id"] = s.poss_id.astype(int); s["release_frame"] = s.release_frame.astype(int)
    d["poss_id"] = d.poss_id.astype(int); d["frame_id"] = d.frame_id.astype(int)
    d = pd.merge_asof(d.sort_values("frame_id"), s.sort_values("release_frame"), left_on="frame_id", right_on="release_frame", by="poss_id", direction="forward")
    d["lead"] = (d.release_frame - d.frame_id) / 25
    keep = ["game_id", "poss_id", "frame_id", "t", "live", "E_team", "T0", "pts", "lead", "shot_kind", "closest_def_dist"]
    k = (d[[f"off_pid_{i}" for i in range(5)]].to_numpy() == d.shooter_id.to_numpy()[:, None])
    d["V_shooter"] = np.where(k.any(1), (d[[f"V_{i}" for i in range(5)]].to_numpy() * k).sum(1), np.nan)
    return d[keep + ["V_shooter"]]


def load(a):
    gid, sh, franks = a
    d = pd.read_parquet(P / f"exposure/{gid}.parquet") if not franks else game_exposure(gid, FR, ThreatModel.load(P / "threat"))
    return moments(d, sh)


_f = json.loads((P / "matchups/fit_summary.json").read_text())
FR = SitParams(np.array([_f["gamma"]]), np.array([_f["sigma"] ** 2]), _f["rho"], "franks")


def reg(d, y, n=400):
    """Least squares y ~ 1 + T0 + E, coefficients per 0.1 points, 95% interval over games."""
    X = np.c_[np.ones(len(d)), d.T0 * 10, d.E_team * 10]; g = d.game_id.to_numpy(); u, i = np.unique(g, return_inverse=True)
    XX = np.zeros((len(u), 3, 3)); Xy = np.zeros((len(u), 3)); np.add.at(XX, i, X[:, :, None] * X[:, None]); np.add.at(Xy, i, X * np.asarray(y, float)[:, None])
    b = np.linalg.solve(XX.sum(0), Xy.sum(0)); r = np.random.default_rng(0)
    B = np.array([np.linalg.solve(XX[k].sum(0), Xy[k].sum(0)) for k in r.integers(0, len(u), (n, len(u)))])
    q = np.quantile(B, [.025, .975], 0).round(4)
    return dict(n=len(d), per_0p1_situation=round(b[1], 4), ci_situation=q[:, 1].tolist(), per_0p1_exposure=round(b[2], 4), ci_exposure=q[:, 2].tolist())


def tests(d):
    out = {}
    for L in (0.6, 1.0, 2.0):
        s = d[(d.lead - L).abs() < 0.11].drop_duplicates(["game_id", "poss_id", "pts", "lead"]).groupby(["game_id", "poss_id"]).tail(1)
        out[f"shot_{L}s_before"] = reg(s, s.pts)
    m = d[(d.t >= 3) & d.live & (((d.t * 5).round() % 5) == 0)]
    y = np.where(m.lead.le(3), m.pts, 0.0)
    out["next_3s"] = reg(m, y); q = pd.qcut(m.E_team, 5, labels=False)
    out["next_3s_by_exposure_fifth"] = [round(float(v), 4) for v in pd.Series(y).groupby(q.to_numpy()).mean()]
    out["shot_within_3s_by_fifth"] = [round(float(v), 4) for v in m.lead.le(3).groupby(q).mean()]
    return out


def main():
    s = pd.read_parquet(P / "tables/shots_all.parquet"); s = s[s.game_date >= "20160101"].copy(); s["pts"] = s.made * s.points_value
    G = {f"{k:010d}": v for k, v in s.groupby("game_id")}; ids = sorted(G)
    with ProcessPoolExecutor(7) as ex:
        d = pd.concat(ex.map(load, [(g, G[g], False) for g in ids])); sub = ids[::4]
        f = pd.concat(ex.map(load, [(g, G[g], True) for g in sub]))
    out = dict(games=len(ids), ours=tests(d), subset_games=len(sub), ours_subset=tests(d[d.game_id.isin([int(g) for g in sub])]), franks_subset=tests(f))
    e = d[(d.t >= 3)].E_team; out["settled_E"] = dict(mean=round(float(e.mean()), 4), share_positive=round(float((e > 0).mean()), 3), quantiles={str(q): round(float(e.quantile(q)), 4) for q in (.05, .1, .25, .5, .75, .9, .95, .99)})
    c = d[(d.shot_kind == "catch_shoot") & d.lead.between(0, 3)].copy(); c["b"] = (c.lead / .4).round() * .4
    c["space"] = pd.cut(c.closest_def_dist, [0, 4, 6, 60], labels=["under 4 ft", "4-6 ft", "over 6 ft"], include_lowest=True)
    out["before_catch_shoot"] = {k: {n: {str(round(b, 1)): round(float(v), 4) for b, v in g[n].groupby(g.b).mean().items()} for n in ("E_team", "V_shooter")} for k, g in c.groupby("space", observed=True)}
    (P / "exposure_check.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))


if __name__ == "__main__":
    main()
