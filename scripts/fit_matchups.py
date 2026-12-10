"""Fit the Franks et al. (2015) matchup HMM on real half-court possessions and compare baselines.

Usage: uv run python scripts/fit_matchups.py --games 60 --per-game 40 --hz 5
Writes data/processed/matchups/fit_summary.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from nba_defense.config import PROCESSED_DIR
from nba_defense.matchups import FRANKS_GAMMA, Batch, Params, fit, nearest_offender, simulate
from nba_defense.possessions import HOOP_RIGHT, normalise
from nba_defense.tracking import load_game

POSS = PROCESSED_DIR / "possessions"
OUT = PROCESSED_DIR / "matchups"


def sequences(gid: str, per_game: int, step: int, rng) -> list:
    poss = pd.read_parquet(POSS / gid / "possessions.parquet")
    lab = pd.read_parquet(POSS / gid / "frame_labels.parquet")
    g = load_game(gid)
    fid = g.frames["frame_id"].to_numpy()
    assert (lab["frame_id"].to_numpy() == fid).all()
    pick = poss.sample(min(per_game, len(poss)), random_state=int(rng.integers(1e9)))
    out = []
    for r in pick.itertuples():
        idx = np.flatnonzero(lab["poss_id"].to_numpy() == r.poss_id)[::step]
        xy, ball = g.xy[idx], g.ball[idx]
        flip = np.full(len(idx), not r.attacks_right)
        xy, ball = normalise(xy, ball, flip)
        off = g.team[idx[0]] == r.offense
        if off.sum() != 5 or not (g.pid[idx] == g.pid[idx[0]]).all():
            continue  # substitution inside the segment: skip
        out.append((xy[:, off], ball[:, :2], xy[:, ~off]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--per-game", type=int, default=40)
    ap.add_argument("--hz", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    gids = sorted(p.name for p in POSS.iterdir())
    gids = list(rng.choice(gids, a.games, replace=False))
    step = 25 // a.hz
    seqs = [s for gid in gids for s in sequences(gid, a.per_game, step, rng)]
    rng.shuffle(seqs)
    half = len(seqs) // 2
    train = Batch.from_sequences(seqs[:half], HOOP_RIGHT)
    test = Batch.from_sequences(seqs[half:], HOOP_RIGHT)
    print(f"{len(seqs)} possessions, {int(train.mask.sum())} train frames, {int(test.mask.sum())} test frames")

    t0 = time.time()
    p, _, hist = fit(train, Params(), max_iter=200, tol=1e-7, verbose=True)
    fit_s = time.time() - t0
    pf, _, _ = fit(train, Params(gamma=np.array(FRANKS_GAMMA)), max_iter=200, tol=1e-7, fix_gamma=True)

    # held-out comparison
    from nba_defense.matchups import forward_backward, log_emission
    post, _, _, ll = forward_backward(log_emission(test, p), test.mask, p.rho)
    post_f, _, _, ll_f = forward_backward(log_emission(test, pf), test.mask, pf.rho)
    m = test.mask[..., None]
    hmm, nn, fr = post.argmax(-1), nearest_offender(test), post_f.argmax(-1)
    n = m.sum() * 5
    agree_nn = float(((hmm == nn) & m).sum() / n)
    agree_franks = float(((hmm == fr) & m).sum() / n)
    sw = lambda z: float((((z[:, 1:] != z[:, :-1]) & test.mask[:, 1:, None]).sum()) / (test.mask[:, 1:].sum() * 5) * a.hz)
    # one defender per ball handler? share of frames where at least one defender is assigned to each offender
    covered = float((np.stack([(hmm == k).any(-1) for k in range(5)], -1).all(-1) & test.mask).sum() / test.mask.sum())
    conf = float((post.max(-1) * m).sum() / n)

    syn, truth = simulate(n_seq=150, T=60, seed=1)
    ps, post_s, _ = fit(syn, Params(), max_iter=200)
    ms = syn.mask[..., None]
    syn_acc_hmm = float(((post_s.argmax(-1) == truth) & ms).sum() / (ms.sum() * 5))
    syn_acc_nn = float(((nearest_offender(syn) == truth) & ms).sum() / (ms.sum() * 5))

    summ = dict(
        games=len(gids), possessions=len(seqs), hz=a.hz, train_frames=int(train.mask.sum()),
        test_frames=int(test.mask.sum()), em_iterations=len(hist) - 1, fit_seconds=round(fit_s, 1),
        gamma=[round(x, 4) for x in p.gamma], sigma=round(float(np.sqrt(p.sigma2)), 3), rho=round(p.rho, 5),
        rho_per_second=round(p.rho ** a.hz, 4),
        franks_fixed_sigma=round(float(np.sqrt(pf.sigma2)), 3), franks_fixed_rho=round(pf.rho, 5),
        test_loglik_per_frame_fitted=round(ll / test.mask.sum(), 3),
        test_loglik_per_frame_franks=round(ll_f / test.mask.sum(), 3),
        agree_hmm_vs_nearest=round(agree_nn, 4), agree_fitted_vs_franks_gamma=round(agree_franks, 4),
        switches_per_defender_per_s_hmm=round(sw(hmm), 3), switches_per_defender_per_s_nearest=round(sw(nn), 3),
        share_frames_all_offenders_guarded=round(covered, 4), mean_max_posterior=round(conf, 4),
        synthetic=dict(true_gamma=list(FRANKS_GAMMA), true_sigma=2.0, true_rho=0.95,
                       fitted_gamma=[round(x, 4) for x in ps.gamma], fitted_sigma=round(float(np.sqrt(ps.sigma2)), 3),
                       fitted_rho=round(ps.rho, 4), acc_hmm=round(syn_acc_hmm, 4), acc_nearest=round(syn_acc_nn, 4)),
    )
    (OUT / "fit_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
