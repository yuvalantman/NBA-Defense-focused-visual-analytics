"""Breakdowns and first RRV for every possession, plus checks on January.

Thresholds: percentiles of smoothed settled E_team over October-December games.
Writes data/processed/breakdowns/breakdowns.parquet, team_rrv.csv and summary.json.
Usage: uv run python scripts/run_breakdowns.py [--high 95] [--low 75] [--workers 7]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nba_defense.breakdowns import HOLD_S, NEED, SETTLE_S, SMOOTH, MIN_S, WINDOW_S, HOOP, possession_breakdowns, signal as curve, used
from nba_defense.config import PROCESSED_DIR as P

COLS = NEED + [f"T_ep_{i}" for i in range(5)]
OUT = P / "breakdowns"


def read(gid):
    d = pd.read_parquet(P / f"exposure/{gid}.parquet", columns=COLS); n = np.arange(len(d)); h = d["handler"].to_numpy()
    xy = np.stack([d[[f"ox_{i}" for i in range(5)]].to_numpy()[n, h], d[[f"oy_{i}" for i in range(5)]].to_numpy()[n, h]], -1)
    d["hoop_dist_handler"] = np.linalg.norm(xy - HOOP, axis=-1); d["T0"] = d[[f"T_ep_{i}" for i in range(5)]].sum(axis=1, min_count=5)
    return d


def signal(gid):
    d = pd.read_parquet(P / f"exposure/{gid}.parquet", columns=["poss_id", "seg", "t", "E_team"])
    x = np.concatenate([curve(g) for _, g in d.groupby(["poss_id", "seg"], sort=False)]); return x[~np.isnan(x)].astype(np.float32)


def work(a):
    gid, sh, cuts = a; d = read(gid); out = {c: [] for c in cuts}; G = list(d.groupby(["poss_id", "seg"], sort=False))
    sh = sh.dropna(subset=["poss_id", "release_frame"]); rel = {int(k): sorted(v.astype(int)) for k, v in sh.groupby("poss_id")["release_frame"]}
    for c in cuts:
        for (pid, _), g in G:
            out[c] += possession_breakdowns(g, *c, rel.get(pid, ()))
    main = pd.DataFrame(out[cuts[0]]); q = d[used(d)]; Q = {k: v for k, v in q.groupby("poss_id")}
    # shots: was a breakdown running at release?  threat of the situation at the last moment before release
    S = []
    for r in sh.itertuples():
        g = Q.get(int(r.poss_id), q[:0]); g = g[(g.frame_id <= r.release_frame) & (g.frame_id >= r.release_frame - 25)]
        if len(g):
            b = main[(main.poss_id == int(r.poss_id)) & (main.start_frame <= r.release_frame) & (main.end_frame >= g.frame_id.iloc[-1])] if len(main) else main
            S.append((int(gid), int(len(b) > 0), r.pts, g.T0.iloc[-1], g.hoop_dist_handler.iloc[-1]))
    F = {c: pd.DataFrame(v).assign(game_id=int(gid)) for c, v in out.items()}
    return F, S, len(q), q.groupby("poss_id").ngroups


def ci(x, g, n=1000):
    z = pd.DataFrame(dict(x=np.asarray(x, float), g=np.asarray(g))).groupby("g")["x"].agg(["sum", "size"]).to_numpy(); i = np.random.default_rng(0).integers(0, len(z), (n, len(z)))
    return [round(float(v), 4) for v in np.quantile(z[i, 0].sum(1) / z[i, 1].sum(1), [.025, .975])]


def describe(b, poss):
    r = b[b.ending == "recovered"]
    return dict(breakdowns=len(b), per_100_possessions=round(100 * len(b) / poss, 1), endings=b.ending.value_counts(normalize=True).round(3).to_dict(), median_duration=round(float(b.duration.median()), 2),
                median_peak=round(float(b.peak_E.median()), 3), recovered=dict(median_removed=round(float(r.removed.median()), 3), median_time=round(float(r.time_to_end.median()), 2),
                median_rate=round(float(r.rate.median()), 3), with_a_pass=round(float(r.passed.mean()), 3)), handler_dist_at_peak={k: round(float(v), 3) for k, v in pd.cut(b.handler_dist_peak, [0, 10, 22, 99], labels=["near", "middle", "far"]).value_counts(normalize=True).items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--high", type=float, default=95); ap.add_argument("--low", type=float, default=75); ap.add_argument("--workers", type=int, default=7); a = ap.parse_args(); t = time.time()
    s = pd.read_parquet(P / "tables/shots_all.parquet"); s["pts"] = s.made * s.points_value; date = s.groupby("game_id")["game_date"].first()
    G = {f"{k:010d}": v[["poss_id", "release_frame", "pts"]] for k, v in s.groupby("game_id")}; tr = [f"{g:010d}" for g in date.index[date < "20160101"]]
    with ProcessPoolExecutor(a.workers) as ex:
        x = np.concatenate(list(ex.map(signal, tr))); q = lambda p: float(np.percentile(x, p))
        cuts = [(q(a.high), q(a.low)), (q(90), q(a.low)), (q(97.5), q(a.low)), (q(a.high), q(50))]
        R = list(ex.map(work, [(g, G[g], cuts) for g in sorted(G)]))
    B = [pd.concat([r[0][c] for r in R], ignore_index=True) for c in cuts]; b = B[0]; poss = sum(r[3] for r in R)
    pa = pd.read_parquet(P / "possessions_all.parquet")[["game_id", "poss_id", "offense", "defense", "period", "clock_start", "outcome", "points"]]
    b = b.merge(pa, on=["game_id", "poss_id"]); b["january"] = b.game_id.map(date) >= "20160101"; OUT.mkdir(exist_ok=True); b.to_parquet(OUT / "breakdowns.parquet", index=False)
    S = pd.DataFrame([y for r in R for y in r[1]], columns=["game_id", "in_breakdown", "pts", "T0", "dist"]); S = S[S.game_id.map(date) >= "20160101"]
    out = dict(settle_s=SETTLE_S, smooth_moments=SMOOTH, min_s=MIN_S, high_pct=a.high, low_pct=a.low, high=round(cuts[0][0], 4), low=round(cuts[0][1], 4), possessions=poss, all=describe(b, poss),
               sensitivity={f"high {h} low {l}": describe(z, poss) for (h, l), z in zip(((90, a.low), (97.5, a.low), (a.high, 50)), B[1:])})
    m = lambda z: dict(n=len(z), points=round(float(z.pts.mean()), 4), ci=ci(z.pts, z.game_id))
    out["january_shots"] = dict(in_breakdown=m(S[S.in_breakdown == 1]), other=m(S[S.in_breakdown == 0]))
    S["bin"] = pd.cut(S.dist, [0, 5, 10, 16, 22, 26, 99]).astype(str) + pd.qcut(S["T0"], 5).astype(str)      # same handler distance and same expected threat
    w = S.groupby(["bin", "in_breakdown"]).pts.agg(["mean", "size"]).unstack().dropna(); k = w["size"][1]
    out["january_shots"]["difference_same_situation"] = round(float(((w["mean"][1] - w["mean"][0]) * k).sum() / k.sum()), 4)
    z = S.merge(w["mean"][0].rename("base"), left_on="bin", right_index=True); z = z[z.in_breakdown == 1]; out["january_shots"]["difference_ci"] = ci(z.pts - z.base, z.game_id)
    J = b[b.january]
    # RRV: percentiles from the training games, and the points scored after the peak in January at the same peak
    tr_b = b[~b.january]
    out["rrv"] = dict(window_s=WINDOW_S, hold_s=HOLD_S, percentiles=[round(float(v), 4) for v in np.percentile(tr_b.rrv, range(101))], share_above_zero=round(float((b.rrv > 0).mean()), 3),
                      mean_by_ending={e: round(float(v), 4) for e, v in b.groupby("ending").rrv.mean().items()})
    after = s.dropna(subset=["poss_id", "release_frame"]).groupby(["game_id", "poss_id"])[["release_frame", "pts"]].apply(lambda z: z.to_numpy()).to_dict()
    y = np.array([sum(p for f, p in after.get((g, p0), ()) if f > fr) for g, p0, fr in zip(J.game_id, J.poss_id, J.peak_frame)])
    X = np.c_[np.ones(len(J)), J.rrv, J.peak_E]; fit = lambda i: np.linalg.lstsq(X[i], y[i], rcond=None)[0][1] / 10
    ix = [np.flatnonzero(J.game_id.to_numpy() == g) for g in J.game_id.unique()]; rng = np.random.default_rng(0); bs = [fit(np.concatenate([ix[i] for i in rng.integers(0, len(ix), len(ix))])) for _ in range(500)]
    out["rrv"]["january_points_after_peak_same_peak"] = dict(n=len(J), per_0p1=round(float(fit(np.arange(len(J)))), 4), ci=[round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])])
    g = b.groupby("defense"); n = pa.groupby("defense").size()
    T = pd.DataFrame(dict(rrv=g.rrv.mean(), per_100=100 * g.size() / n, recovered=g.ending.apply(lambda v: (v == "recovered").mean()), peak=g.peak_E.median(), rate=b[b.ending == "recovered"].groupby("defense").rate.median(), time=b[b.ending == "recovered"].groupby("defense").time_to_end.median()))
    half = b.game_id.rank(method="dense") % 2 == 0; f = lambda z, y: (z.groupby("defense").size() / y.groupby("defense").size())
    pr = pa.game_id.isin(b[half].game_id); h1, h2 = b[half], b[~half]; rec = lambda z: z.groupby("defense").ending.apply(lambda v: (v == "recovered").mean()); rt = lambda z: z[z.ending == "recovered"].groupby("defense").rate.median()
    out["team_split_half_correlation"] = dict(breakdown_rate=round(float(f(h1, pa[pr]).corr(f(h2, pa[~pr]))), 2), recovered_share=round(float(rec(h1).corr(rec(h2))), 2), recovery_rate=round(float(rt(h1).corr(rt(h2))), 2), rrv=round(float(h1.groupby("defense").rrv.mean().corr(h2.groupby("defense").rrv.mean())), 2))
    out["january_n"] = len(J); T.round(4).to_csv(OUT / "team_rrv.csv"); (OUT / "summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out)); print(T.describe().loc[["min", "50%", "max"]].round(3).to_string()); print("seconds", round(time.time() - t))


if __name__ == "__main__":
    main()
