"""Fit ball access and shot value on October-December games, test on January games.

Writes data/processed/threat/threat_model.json (coefficients, held-out results) and access_trees.joblib.
Usage: uv run python scripts/fit_threat.py [--poss-share 0.25] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from nba_defense.config import PROCESSED_DIR
from nba_defense.threat import ACCESS_NAMES, MAX_SHOT_FT, VALUE_NAMES, MONOTONE, TREE_NAMES, access_features, access_tree_features, value_features

T = PROCESSED_DIR / "tables"
OUT = PROCESSED_DIR / "threat"
COLS = ["poss_id", "is_holder", "dist_ball", "lane_open", "own_open", "dist_hoop", "speed_to_hoop", "x", "y", "label"]


def load_access(a):
    gid, share = a
    d = pd.read_parquet(T / "access" / f"{gid:010d}.parquet", columns=COLS)
    rng = np.random.default_rng(gid); p = d["poss_id"].unique()
    d = d[d["poss_id"].isin(p[rng.random(len(p)) < share])]
    X = access_features(*[d[c].to_numpy(float) for c in COLS[1:7]]).reshape(-1, 5, len(ACCESS_NAMES))
    y = d["label"].to_numpy().reshape(-1, 5)
    assert (y.sum(1) <= 1).all() and (X[..., 0].sum(1) == 1).all()
    ok = y.sum(1) == 1   # about 0.02% of moments: the next holder is not in this lineup
    c = [d[k].to_numpy(float).reshape(-1, 5)[ok] for k in COLS[1:9]]
    return X[ok].astype(np.float32), y[ok].argmax(1).astype(np.int8), np.full(int(ok.sum()), gid), int((~ok).sum()), access_tree_features(*c)


def logp(X, w):
    u = X @ w.astype(np.float32); m = u.max(1, keepdims=True)
    return u - m - np.log(np.exp(u - m).sum(1, keepdims=True))


def fit_logit(X, y, l2=1e-6):
    n = len(y); r = np.arange(n)
    def f(w):
        lp = logp(X, w); p = np.exp(lp); p[r, y] -= 1
        return -lp[r, y].mean(dtype=float) + l2 * w @ w, np.einsum("nk,nkf->f", p, X, dtype=np.float64) / n + 2 * l2 * w
    res = minimize(f, np.zeros(X.shape[2]), jac=True, method="L-BFGS-B", options=dict(maxiter=200))
    return res.x, bool(res.success)


def boot(diff, games, n=1000):
    """95% interval of a mean difference, resampling games."""
    g = pd.DataFrame(dict(d=diff, g=games)).groupby("g")["d"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(0).integers(0, len(g), (n, len(g)))
    b = g[i, 0].sum(1) / g[i, 1].sum(1)
    return [round(float(x), 5) for x in np.quantile(b, [.025, .975])]


def calib(p, y, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    c = pd.DataFrame(dict(p=p, y=y)).groupby(q, observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return c.round(4).to_dict("list"), round(float((abs(c.p - c.y) * c.n).sum() / c.n.sum()), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poss-share", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); t0 = time.time()
    s = pd.read_parquet(T / "shots_all.parquet")
    date = s.groupby("game_id")["game_date"].first()
    tr = date.index[date < "20160101"]; te = date.index[date >= "20160101"]
    out = dict(train_games=len(tr), test_games=len(te), train_dates=[date[tr].min(), date[tr].max()],
               test_dates=[date[te].min(), date[te].max()], poss_share=a.poss_share)

    # ---- access
    with ProcessPoolExecutor(a.workers) as ex:
        A = list(ex.map(load_access, [(int(g), a.poss_share) for g in tr], chunksize=8))
        E = list(ex.map(load_access, [(int(g), a.poss_share) for g in te], chunksize=8))
    X, y = np.concatenate([q[0] for q in A]), np.concatenate([q[1] for q in A]); drop = sum(q[3] for q in A + E)
    Xe, ye, ge = (np.concatenate([q[i] for q in E]) for i in range(3))
    Z, Ze = np.concatenate([q[4] for q in A]), np.concatenate([q[4] for q in E]); gt = np.concatenate([q[2] for q in A]); del A, E
    r = np.arange(len(ye)); models = {"full": list(range(10)), "no_defense": [0, 2, 3, 4, 5, 8, 9], "holder_only": [0]}
    ll, w = {}, {}
    for k, c in models.items():
        w[k], ok = fit_logit(X[:, :, c], y); assert ok, k
        lp = logp(Xe[:, :, c], w[k]); ll[k] = -lp[r, ye]
        if k == "full":
            P = np.exp(lp); hold = Xe[r, ye, 0] == 1; off = Xe[..., 0] == 0
            top = P.argmax(1) == ye
            P2 = np.where(off, P, -1); mv = ~hold
            recv = (P2.argmax(1) == ye)[mv].mean()
            cal, ece = calib(P[off], (np.arange(5) == ye[:, None])[off])
    d = np.where(Xe[..., 0] == 0, Xe[..., 4], 9)
    out["access"] = dict(features=ACCESS_NAMES, coef=w["full"].tolist(), train_frames=len(y), test_frames=len(ye), dropped_no_label=drop,
        test_logloss={k: round(float(v.mean()), 4) for k, v in ll.items()},
        gain_from_defense=round(float((ll["no_defense"] - ll["full"]).mean()), 5), gain_ci=boot(ll["no_defense"] - ll["full"], ge),
        holder_keeps_share=round(float(hold.mean()), 4), top1=round(float(top.mean()), 4),
        receiver_top1=round(float(recv), 4), receiver_top1_nearest_to_ball=round(float((d.argmin(1) == ye)[mv].mean()), 4),
        offball_calibration=cal, offball_calibration_error=ece)

    # ---- access, boosted trees: calibration power chosen on December, then refitted on all training games
    dec = np.isin(gt, date.index[date >= "20151201"]); lab = np.arange(5) == y[:, None]
    new = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False,
                                                 monotonic_cst=MONOTONE, random_state=0)
    prob = lambda m, F: m.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(-1, 5)
    def nll(q, y, pw):
        q = q ** pw; q = q / q.sum(1, keepdims=True); return -np.log(q[np.arange(len(y)), y]), q
    q = prob(new().fit(Z[~dec].reshape(-1, Z.shape[-1]), lab[~dec].ravel()), Z[dec])
    grid = np.round(np.arange(0.8, 1.31, 0.02), 2); power = float(grid[np.argmin([nll(q, y[dec], k)[0].mean() for k in grid])])
    m = new().fit(Z.reshape(-1, Z.shape[-1]), lab.ravel()); OUT.mkdir(parents=True, exist_ok=True); joblib.dump(m, OUT / "access_trees.joblib")
    l, P = nll(prob(m, Ze), ye, power); cal, ece = calib(P[off], (np.arange(5) == ye[:, None])[off])
    out["access"] = dict(model="HistGradientBoostingClassifier", params=dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=31),
        features=TREE_NAMES, monotone=MONOTONE, power=power, train_frames=len(y), test_frames=len(ye), test_logloss=round(float(l.mean()), 4),
        top1=round(float((P.argmax(1) == ye).mean()), 4), receiver_top1=round(float((np.where(off, P, -1).argmax(1) == ye)[mv].mean()), 4),
        gain_over_logit_ci=boot(ll["full"] - l, ge), offball_calibration=cal, offball_calibration_error=ece, simple_logit=out["access"])

    # ---- value
    s["january"] = s["game_id"].isin(te)
    miss = s["release_frame"].isna(); bad = s["suspect"] == 1
    out["shot_selection"] = dict(make_all=round(s.made.mean(), 4), make_no_release=round(s[miss].made.mean(), 4),
        make_suspect=round(s[bad].made.mean(), 4), make_used=round(s[~miss & ~bad].made.mean(), 4))
    u = s[~miss & ~bad & (s["dist_hoop"] <= MAX_SHOT_FT)]
    F = value_features(u.dist_hoop, u.closest_def_dist, u.points_value == 3); m = u.made.to_numpy(); j = u.january.to_numpy()
    pts = u.points_value.to_numpy(); pr, vl = {}, {}
    for k, c in {"full": list(range(13)), "no_defense": list(range(8)), "constant": [0]}.items():
        lr = LogisticRegression(C=1e4, fit_intercept=False, max_iter=5000, tol=1e-8).fit(F[~j][:, c], m[~j])
        p = lr.predict_proba(F[j][:, c])[:, 1]; pr[k] = p; vl[k] = -np.where(m[j] == 1, np.log(p), np.log(1 - p))
        if k == "full": coef = lr.coef_[0].tolist()
    cal, ece = calib(pr["full"], m[j]); gj = u.game_id.to_numpy()[j]
    ep = pr["full"] * pts[j]
    out["value"] = dict(features=VALUE_NAMES, coef=coef, train_shots=int((~j).sum()), test_shots=int(j.sum()),
        test_logloss={k: round(float(v.mean()), 4) for k, v in vl.items()},
        gain_from_defense=round(float((vl["no_defense"] - vl["full"]).mean()), 5), gain_ci=boot(vl["no_defense"] - vl["full"], gj),
        test_points_per_shot=dict(predicted=round(float(ep.mean()), 4), actual=round(float((m[j] * pts[j]).mean()), 4)),
        calibration=cal, calibration_error=ece)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "threat_model.json").write_text(json.dumps(out, indent=1))
    a_ = out['access']; print({k: a_[k] for k in ('power','test_logloss','top1','receiver_top1','offball_calibration_error','gain_over_logit_ci','train_frames','test_frames')}, out['value']['test_logloss']); print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
