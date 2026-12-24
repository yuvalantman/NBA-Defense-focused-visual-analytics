"""Exposure: threat with the real defenders minus threat with defenders at their expected positions.

E_team = sum_k [T_k(D) - T_k(EP)]                      all five defenders moved
E_j    = T_team(D) - T_team(D with only j at EP_j)     one defender moved
d_j    = |D_j - EP_j| / sigma_j                        distance in typical spreads (for the viewer)
Points. Positive = looser than typical defense, zero = typical, negative = tighter.
The offense, the ball and the handler stay fixed; openness and lanes are recomputed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR
from .expected import SitParams, expected_position_soft
from .possessions import HOOP_RIGHT, after_shot, normalise
from .threat import ThreatModel
from .tracking import load_game

STEP_S = 0.2


def exposure(O, D, B, holder, speed, EP, model: ThreatModel):
    """All (n, ...). One call of the access model for the seven defender configurations."""
    n = len(O); conf = [D, EP]
    for j in range(5):
        x = D.copy(); x[:, j] = EP[:, j]; conf.append(x)
    r = lambda a: np.concatenate([a] * 7)
    A, V, T = model.threat(r(O), np.concatenate(conf), r(B), r(holder), r(speed))
    T = T.reshape(7, n, 5); team = T.sum(-1)
    return dict(A=A[:n], V=V[:n], T=T[0], T_ep=T[1], E_team=team[0] - team[1], 
                E_def=(team[0][None] - team[2:]).T)


def fill(a, ok):
    """Linear interpolation over frames with no handler (ball in the air); nothing after the last touch."""
    i = np.flatnonzero(ok); t = np.arange(len(ok)); a = np.asarray(a, float); s = a.shape
    f = a.reshape(len(ok), -1).copy()
    for c in range(f.shape[1]):
        f[:, c] = np.interp(t, i, f[i, c], left=np.nan, right=np.nan)
    return f.reshape(s)


def game_exposure(gid: str, p: SitParams, model: ThreatModel) -> pd.DataFrame:
    P = PROCESSED_DIR; g = load_game(gid); fid = g.frames["frame_id"].to_numpy()
    m = pd.read_parquet(P / f"matchups/games/{gid}.parquet")
    ps = pd.read_parquet(P / f"possessions/{gid}/possessions.parquet").set_index("poss_id")
    hid = pd.read_parquet(P / f"possessions/{gid}/frame_labels.parquet", columns=["handler_id"])["handler_id"].to_numpy()
    sh = pd.read_parquet(P / f"tables/shots/{gid}.parquet", columns=["poss_id", "release_frame"]).dropna(); rel = {int(k): v.to_numpy() for k, v in sh.groupby("poss_id")["release_frame"]}
    seg = []
    for (pid, s), d in m.groupby(["poss_id", "seg"], sort=False):
        r = ps.loc[pid]; ix = np.searchsorted(fid, d["frame_id"])
        xy, b = normalise(g.xy[ix], g.ball[ix], np.full(len(ix), not r["attacks_right"]))
        off = g.team[ix[0]] == r["offense"]; O, D, B = xy[:, off], xy[:, ~off], b[:, :2]
        hm = hid[ix][:, None] == g.pid[ix[0]][off]; ok = hm.any(1)
        aft = after_shot(d["frame_id"].to_numpy(), rel.get(int(pid), []), ok); ok = ok & ~aft      # nothing is measured after a shot
        if ok.sum() < 3:
            continue
        h = pd.Series(np.where(ok, hm.argmax(1), np.nan)).ffill().bfill().to_numpy().astype(int)
        dh = np.linalg.norm(O - HOOP_RIGHT, axis=-1); sp = np.zeros_like(dh); sp[1:] = (dh[:-1] - dh[1:]) / STEP_S
        post = d[[f"p_{j}{k}" for j in range(5) for k in range(5)]].to_numpy(float).reshape(-1, 5, 5)   # Franks' matchups
        EP, sig = expected_position_soft(O, B, h, post, p)
        seg.append(dict(d=d, O=O, D=D, B=B, z=b[:, 2], h=h, ok=ok, aft=aft, sp=sp, post=post, EP=EP, sig=sig,
                        t=(d["frame_id"].to_numpy() - r["frame_start"]) / 25))
    cat = lambda k: np.concatenate([q[k][q["ok"]] for q in seg])
    R = exposure(cat("O"), cat("D"), cat("B"), cat("h"), cat("sp"), cat("EP"), model)
    out, a = [], 0
    for q in seg:
        n, ok = len(q["ok"]), q["ok"]; b = a + ok.sum(); d = q["d"]
        c = {k: d[k].to_numpy() for k in ["game_id", "poss_id", "seg", "frame_id"] + [f"{s}_pid_{i}" for s in ("off", "def") for i in range(5)]}
        c |= dict(t=q["t"], handler=q["h"].astype(np.int8), live=ok, ball_x=q["B"][:, 0], ball_y=q["B"][:, 1], ball_z=q["z"])
        F = {}
        for k, v in R.items():
            full = np.zeros((n,) + v.shape[1:]); full[ok] = v[a:b]; F[k] = fill(full, ok); F[k][q["aft"]] = np.nan
        a = b
        c["E_team"] = F["E_team"]
        for i in range(5):
            for nm in ("A", "V", "T", "T_ep"):
                c[f"{nm}_{i}"] = F[nm][:, i]
            c[f"E_{i}"] = F["E_def"][:, i]; c[f"d_{i}"] = np.linalg.norm(q["D"][:, i] - q["EP"][:, i], axis=-1) / q["sig"][:, i]
            for nm, arr in (("o", q["O"]), ("def", q["D"]), ("ep", q["EP"])):
                c[f"{nm}x_{i}"], c[f"{nm}y_{i}"] = arr[:, i, 0], arr[:, i, 1]
            for k in range(5):
                c[f"p_{i}{k}"] = q["post"][:, i, k]
        out.append(pd.DataFrame(c))
    df = pd.concat(out, ignore_index=True); f8 = df.select_dtypes("float64").columns
    return df.astype({k: np.float32 for k in f8})
