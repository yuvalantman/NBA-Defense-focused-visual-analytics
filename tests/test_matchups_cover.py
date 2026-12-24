import numpy as np

from nba_defense.matchups import FRANKS_GAMMA, Params, forward_backward, forward_backward_cover, log_emission, simulate


def test_price_zero_is_franks():
    b, _ = simulate(n_seq=6, T=20); p = Params(np.array(FRANKS_GAMMA), 4.0, .95); E = log_emission(b, p)
    assert np.abs(forward_backward_cover(E, b.mask, p.rho, 0.0) - forward_backward(E, b.mask, p.rho)[0]).max() < 1e-3


def test_a_higher_price_leaves_fewer_offenders_without_a_defender():
    b, _ = simulate(n_seq=30, T=30); p = Params(np.array(FRANKS_GAMMA), 4.0, .95); E = log_emission(b, p)
    left = []
    for price in (0.0, 2.0, 6.0):
        w = forward_backward_cover(E, b.mask, p.rho, price); assert np.allclose(w.sum(-1), 1); h = w.argmax(-1)
        left.append(np.mean([5 - len(set(x)) for x in h.reshape(-1, 5)]))
    assert left[0] > left[1] > left[2]
