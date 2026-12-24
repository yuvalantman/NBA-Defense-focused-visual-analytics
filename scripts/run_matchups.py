"""Apply the fitted matchup HMM (Franks et al. 2015, re-derived EM) to every half-court possession.

Uses the parameters in data/processed/matchups/fit_summary.json (fitted at 5 Hz by fit_matchups.py)
and runs forward-backward on every possession of every game at the same rate.
A possession with a substitution inside it is split into runs with a constant lineup.

Writes data/processed/matchups/games/<game_id>.parquet: one row per 5 Hz frame, with
  game_id, poss_id, seg, frame_id, off_pid_0..4, def_pid_0..4,
  p_<j><k> = P(defender slot j guards offender slot k)   (float32, rows over k sum to 1)
  hmm_<j> (argmax offender slot), near_<j> (nearest offender slot)
and data/qa/matchups_log.csv (one row per game).
Usage: uv run python scripts/run_matchups.py --workers 6 [--limit N]
"""
from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nba_defense.config import PROCESSED_DIR, QA_DIR
from nba_defense.matchups import Batch, Params, forward_backward, forward_backward_cover, log_emission, nearest_offender
from nba_defense.possessions import HOOP_RIGHT, normalise
from nba_defense.tracking import load_game

POSS = PROCESSED_DIR / "possessions"
OUT = PROCESSED_DIR / "matchups" / "games"
SUMMARY = PROCESSED_DIR / "matchups" / "fit_summary.json"
MIN_STEPS = 3  # shorter lineup runs are dropped (under 0.6 s)


def load_params() -> tuple[Params, int]:
    s = json.loads(SUMMARY.read_text())
    return Params(np.array(s["gamma"]), float(s["sigma"]) ** 2, float(s["rho"])), int(s["hz"])


def runs(pids: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs over which the 10 player ids stay the same."""
    change = np.flatnonzero((pids[1:] != pids[:-1]).any(-1)) + 1
    edges = np.r_[0, change, len(pids)]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def work(args) -> dict:
    gid, p, step, price = args
    try:
        poss = pd.read_parquet(POSS / gid / "possessions.parquet")
        lab = pd.read_parquet(POSS / gid / "frame_labels.parquet")
        g = load_game(gid)
        fid = g.frames["frame_id"].to_numpy()
        assert (lab["frame_id"].to_numpy() == fid).all()
        pos_of = lab["poss_id"].to_numpy()
        seqs, meta = [], []
        short = 0
        for r in poss.itertuples():
            idx_all = np.flatnonzero(pos_of == r.poss_id)[::step]
            for s, (a, b) in enumerate(runs(g.pid[idx_all])):
                idx = idx_all[a:b]
                if len(idx) < MIN_STEPS:
                    short += 1
                    continue
                off = g.team[idx[0]] == r.offense
                if off.sum() != 5:
                    short += 1
                    continue
                xy, ball = normalise(g.xy[idx], g.ball[idx], np.full(len(idx), not r.attacks_right))
                seqs.append((xy[:, off], ball[:, :2], xy[:, ~off]))
                meta.append((r.poss_id, s, fid[idx], g.pid[idx[0]][off], g.pid[idx[0]][~off]))
        batch = Batch.from_sequences(seqs, HOOP_RIGHT)
        logE = log_emission(batch, p); post, _, _, ll = forward_backward(logE, batch.mask, p.rho)
        if price > 0:                                                  # ll stays that of Franks' model
            post = forward_backward_cover(logE, batch.mask, p.rho, price)
        hmm, near = post.argmax(-1), nearest_offender(batch)
        parts = []
        for i, (pid_, s, f, op, dp) in enumerate(meta):
            t = len(f)
            d = {"game_id": np.int32(int(gid)), "poss_id": np.int32(pid_), "seg": np.int16(s), "frame_id": f}
            for k in range(5):
                d[f"off_pid_{k}"] = np.int32(op[k]); d[f"def_pid_{k}"] = np.int32(dp[k])
            for j in range(5):
                for k in range(5):
                    d[f"p_{j}{k}"] = post[i, :t, j, k].astype(np.float32)
            for j in range(5):
                d[f"hmm_{j}"] = hmm[i, :t, j].astype(np.int8); d[f"near_{j}"] = near[i, :t, j].astype(np.int8)
            parts.append(pd.DataFrame(d))
        df = pd.concat(parts, ignore_index=True)
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / f"{gid}.parquet", index=False, compression="zstd")
        m = batch.mask
        H = hmm[m]                                                     # frames x 5 defenders
        covered = np.stack([(H == k).any(-1) for k in range(5)], -1).all(-1)
        return dict(game_id=int(gid), status="ok", possessions=len(poss),
                    possessions_used=len({x[0] for x in meta}), segments=len(meta), segments_dropped=short,
                    frames_5hz=int(m.sum()), loglik_per_frame=float(ll / m.sum()),
                    agree_nearest=float((H == near[m]).mean()), all_offenders_guarded=float(covered.mean()),
                    mean_max_posterior=float(post.max(-1)[m].mean()))
    except Exception as e:
        return dict(game_id=int(gid), status="failed", message=f"{type(e).__name__}: {e}",
                    tb=traceback.format_exc(limit=3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--uncovered-price", type=float, default=4.0, help="4 = our default, chosen on December; 0 = Franks' original model; see forward_backward_cover")
    a = ap.parse_args()
    p, hz = load_params()
    step = 25 // hz
    print(f"params: gamma={np.round(p.gamma, 4)}, sigma={np.sqrt(p.sigma2):.3f}, rho={p.rho:.5f} at {hz} Hz")
    gids = sorted(x.name for x in POSS.iterdir())
    if a.limit:
        gids = gids[: a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(work, [(g, p, step, a.uncovered_price) for g in gids], chunksize=1))
    log = pd.DataFrame(rows)
    log.to_csv(QA_DIR / "matchups_log.csv", index=False)
    print(log["status"].value_counts().to_dict())
    if (log["status"] == "failed").any():
        print(log.loc[log["status"] == "failed", ["game_id", "message"]].head(10).to_string())
    ok = log[log["status"] == "ok"]
    tot = ok[["possessions", "possessions_used", "segments", "segments_dropped", "frames_5hz"]].sum()
    print(tot.to_string())
    w = ok["frames_5hz"] / ok["frames_5hz"].sum()
    for c in ("agree_nearest", "all_offenders_guarded", "mean_max_posterior", "loglik_per_frame"):
        print(c, round(float((ok[c] * w).sum()), 4))


if __name__ == "__main__":
    main()
