import numpy as np

from nba_defense.expected import SitParams, expected_position_soft, fit_em, situations, expected_position
from nba_defense.exposure import exposure
from nba_defense.matchups import Params, fit, simulate
from nba_defense.possessions import HOOP_RIGHT


class Pool:
    map = staticmethod(map)


def _batch():
    b, _ = simulate(n_seq=60, T=40, sigma2=4.0, seed=5)
    holder = np.linalg.norm(b.O - b.B[:, :, None], axis=-1).argmin(-1)
    return b, (b.O, b.B, b.D, holder, b.mask)


def test_one_situation_is_the_franks_model():
    b, q = _batch()
    p, h = fit_em([q], "franks", True, max_iter=100, tol=1e-9, pool=Pool)
    r, _, _ = fit(b, Params(), max_iter=200, tol=1e-9)
    assert np.allclose(p.gamma[0], r.gamma, atol=1e-3) and abs(p.sigma2[0] - r.sigma2) < 1e-2
    assert (np.diff(h) > -1e-6).all()


def test_weights_sum_to_one_and_likelihood_rises():
    _, q = _batch()
    p, h = fit_em([q], "zones", False, max_iter=10, tol=0, pool=Pool)
    assert np.allclose(p.gamma.sum(1), 1) and (np.diff(h) > -1e-6).all()


def test_soft_weights_equal_hard_weights_away_from_cutoffs():
    rng = np.random.default_rng(0)
    p = SitParams.start("full"); p.gamma = rng.dirichlet([5, 2, 3], 15)
    O = rng.uniform([50, 1], [92, 49], (200, 5, 2)); h = rng.integers(0, 5, 200); B = O[np.arange(200), h]; w = np.tile(np.eye(5), (200, 1, 1))
    hard = expected_position(O, B, situations(O, B, h), w, p); soft, _ = expected_position_soft(O, B, h, w, p)
    d = np.linalg.norm(O - HOOP_RIGHT, axis=-1); b = np.linalg.norm(O - B[:, None], axis=-1)
    ok = (abs(d - 10) > 2) & (abs(d - 22) > 2) & (abs(b - 20) > 3)
    ok &= abs(np.linalg.norm(B - HOOP_RIGHT, axis=-1) - 15)[:, None] > 3
    assert ok.sum() >= 200 and np.allclose(hard[ok], soft[ok])


class Toy:
    def threat(self, O, D, B, holder, speed):
        V = np.minimum(np.linalg.norm(O[:, :, None] - D[:, None], axis=-1).min(-1), 10) / 10
        return np.full(V.shape, 0.2), V, 0.2 * V


def test_exposure_is_zero_at_the_expected_position_and_attributes_one_move():
    rng = np.random.default_rng(1); O = rng.uniform([50, 0], [90, 50], (20, 5, 2)); EP = O + 1.0; h = np.zeros(20, int); s = np.zeros((20, 5))
    r = exposure(O, EP.copy(), O[:, 0], h, s, EP, Toy())
    assert np.allclose(r["E_team"], 0) and np.allclose(r["E_def"], 0)
    D = EP.copy(); D[:, 2] += 4
    r = exposure(O, D, O[:, 0], h, s, EP, Toy())
    assert np.allclose(r["E_def"][:, 2], r["E_team"]) and np.allclose(r["E_def"][:, [0, 1, 3, 4]], 0)
