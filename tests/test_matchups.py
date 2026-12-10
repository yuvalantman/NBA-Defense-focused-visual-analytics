import numpy as np

from nba_defense.matchups import FRANKS_GAMMA, Params, fit, nearest_offender, simulate


def test_em_recovers_known_parameters():
    batch, truth = simulate(n_seq=150, T=60, sigma2=4.0, rho=0.95, seed=1)
    p, post, hist = fit(batch, Params(), max_iter=200)
    assert np.allclose(p.gamma, FRANKS_GAMMA, atol=0.02), p.gamma
    assert abs(p.sigma2 - 4.0) < 0.3, p.sigma2
    assert abs(p.rho - 0.95) < 0.01, p.rho
    assert abs(p.gamma.sum() - 1) < 1e-9


def test_loglik_never_decreases():
    batch, _ = simulate(n_seq=60, T=40, seed=2)
    _, _, hist = fit(batch, Params(), max_iter=40, tol=0)
    assert all(b >= a - 1e-6 * abs(a) for a, b in zip(hist, hist[1:]))


def test_hmm_beats_nearest_defender_on_synthetic():
    batch, truth = simulate(n_seq=150, T=60, seed=3)
    _, post, _ = fit(batch, Params(), max_iter=200)
    m = batch.mask[..., None]
    acc_hmm = ((post.argmax(-1) == truth) & m).sum() / (m.sum() * 5)
    acc_nn = ((nearest_offender(batch) == truth) & m).sum() / (m.sum() * 5)
    assert acc_hmm > 0.9 and acc_hmm > acc_nn, (acc_hmm, acc_nn)


def test_padding_does_not_change_the_fit():
    from nba_defense.matchups import Batch
    batch, _ = simulate(n_seq=40, T=50, seed=4)
    seqs = [(batch.O[i], batch.B[i], batch.D[i]) for i in range(40)]
    seqs[0] = tuple(a[:20] for a in seqs[0])          # one short sequence -> padding
    b2 = Batch.from_sequences(seqs, batch.H)
    b3 = Batch.from_sequences(seqs + [tuple(a[:5] for a in seqs[1])], batch.H)
    p2, _, _ = fit(b2, max_iter=30, tol=0)
    p3, _, _ = fit(Batch(b3.O[:40], b3.B[:40], b3.D[:40], b3.mask[:40], b3.H), max_iter=30, tol=0)
    assert np.allclose(p2.gamma, p3.gamma, atol=1e-8) and abs(p2.rho - p3.rho) < 1e-10
