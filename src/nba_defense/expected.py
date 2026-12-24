"""Expected position: Franks et al. (2015) canonical point with weights that depend on the situation.

  mu_tk  = g_o[s] O_tk + g_b[s] B_t + g_h[s] H,   g_o + g_b + g_h = 1,   s = s(t, k) the situation
  D_tj | I_tj = k ~ N(mu_tk, sigma2[s] I_2),      I_tj Markov: stay rho, switch (1 - rho)/4
  EP_tj  = sum_k p_tjk mu_tk
A situation depends only on the offender, the ball and the hoop, never on the defenders, so the
expected position cannot hide a team-wide mistake. One situation = Franks' model.

In the pipeline p_tjk is Franks' own model (run_matchups.py) and only the weights are fitted here, in one
exact weighted least-squares step (scripts/fit_expected.py). fit_em below refits matchups and weights together;
it is kept for tests and comparison, because better position likelihood does not prove better matchups.

EM. E-step: unchanged forward-backward. M-step: the expected log-likelihood splits into one weighted
least-squares problem per situation (weights p_tjk), so every update is closed form, as in matchups.py.
For the ball handler O and B nearly coincide, so g_b is set to 0 and only g_o is estimated.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .matchups import Batch, forward_backward
from .possessions import HOOP_RIGHT

NEAR_FT, MID_FT = 10.0, 22.0      # distance of the man from the hoop
FAR_BALL_FT = 20.0                # man further than this from the ball
BALL_DEEP_FT = 15.0               # ball this close to the hoop: the defense collapses


def situations(O, B, holder, scheme: str = "full"):
    """Index of each offender's situation. O (...,5,2), B (...,2), holder (...,) slot -> (...,5) int."""
    d = np.linalg.norm(O - HOOP_RIGHT, axis=-1)
    z = (d > NEAR_FT) * 1 + (d > MID_FT) * 1
    on = np.arange(5) == np.asarray(holder)[..., None]
    if scheme == "franks":
        return np.zeros(z.shape, int)
    if scheme == "onoff":
        return on * 1
    if scheme == "zones":
        return np.where(on, z, 3 + z)
    far = np.linalg.norm(O - B[..., None, :], axis=-1) > FAR_BALL_FT
    if scheme == "far":
        return np.where(on, z, 3 + z + 3 * far)
    deep = np.linalg.norm(B - HOOP_RIGHT, axis=-1)[..., None] < BALL_DEEP_FT
    return np.where(on, z, 3 + z + 3 * far + 6 * deep)            # "full": 15 situations


N_SIT = dict(franks=1, onoff=2, zones=6, far=9, full=15)
N_ON = dict(franks=0, onoff=0, zones=3, far=3, full=3)            # first N_ON situations are the handler
SITUATION_NAMES = [f"handler, {z}" for z in ("near", "middle", "far")] + [
    f"off ball, {z}, {b}, {e}" for e in ("ball outside", "ball deep") for b in ("close to ball", "far from ball")
    for z in ("near", "middle", "far")]


@dataclass
class SitParams:
    gamma: np.ndarray      # (S, 3) offender, ball, hoop
    sigma2: np.ndarray     # (S,)
    rho: float
    scheme: str

    @staticmethod
    def start(scheme):
        n = N_SIT[scheme]
        g = np.tile([0.62, 0.11, 0.27], (n, 1))
        for q in on_index(scheme):
            g[q] = [0.78, 0, 0.22]
        return SitParams(g, np.full(n, 9.0), 0.98, scheme)

    def save(self, path, **extra):
        Path(path).write_text(json.dumps(dict(scheme=self.scheme, gamma=self.gamma.tolist(),
                              sigma2=self.sigma2.tolist(), rho=self.rho, **extra), indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        return SitParams(np.array(d["gamma"]), np.array(d["sigma2"]), d["rho"], d["scheme"])


def on_index(scheme):
    return [1] if scheme == "onoff" else list(range(N_ON[scheme]))


def canonical_s(O, B, s, p: SitParams):
    g = p.gamma[s]
    return g[..., :1] * O + g[..., 1:2] * B[..., None, :] + g[..., 2:] * HOOP_RIGHT


def log_emission_s(O, B, D, s, p: SitParams):
    mu = canonical_s(O, B, s, p)
    sq = ((D[..., :, None, :] - mu[..., None, :, :]) ** 2).sum(-1)
    v = p.sigma2[s][..., None, :]
    return -sq / (2 * v) - np.log(2 * np.pi * v)


def expected_position(O, B, s, post, p: SitParams):
    return np.einsum("...jk,...kc->...jc", post, canonical_s(O, B, s, p))


def e_step(a):
    """One batch (O, B, D, holder, mask) -> sufficient statistics per situation, stays, switches, loglik."""
    (O, B, D, holder, mask), p = a
    s = situations(O, B, holder, p.scheme)
    post, S, C, ll = forward_backward(log_emission_s(O, B, D, s, p), mask, p.rho)
    w = post * mask[..., None, None]
    x1 = (O - HOOP_RIGHT)[:, :, None]; x2 = (B - HOOP_RIGHT)[:, :, None, None]; y = (D - HOOP_RIGHT)[:, :, :, None]
    terms = [(x1 * x1).sum(-1), (x1 * x2).sum(-1), (x2 * x2).sum(-1), (x1 * y).sum(-1), (x2 * y).sum(-1), (y * y).sum(-1), 1.0]
    idx = np.broadcast_to(s[:, :, None], w.shape).ravel()
    st = np.stack([np.bincount(idx, (w * t).ravel(), N_SIT[p.scheme]) for t in terms], 1)
    return st, S, C, ll, int(mask.sum())


def solve(st, S, C, scheme, one_sigma=False):
    """Closed-form M-step from the summed statistics."""
    g = np.zeros((len(st), 3)); rss = np.zeros(len(st)); on = on_index(scheme)
    for q, (a11, a12, a22, b1, b2, yy, n) in enumerate(st):
        go, gb = (b1 / a11, 0.0) if q in on else np.linalg.solve([[a11, a12], [a12, a22]], [b1, b2])
        g[q] = go, gb, 1 - go - gb
        rss[q] = yy - 2 * go * b1 - 2 * gb * b2 + go**2 * a11 + 2 * go * gb * a12 + gb**2 * a22
    n = st[:, 6]
    s2 = np.full(len(st), rss.sum() / (2 * n.sum())) if one_sigma else rss / (2 * n)
    return SitParams(g, s2, float(S / (S + C)), scheme)


def fit_em(batches, scheme="full", one_sigma=False, max_iter=30, tol=1e-6, workers=4, pool=None):
    p, hist = SitParams.start(scheme), []
    ex = pool or ProcessPoolExecutor(workers)
    for _ in range(max_iter):
        r = list(ex.map(e_step, [(b, p) for b in batches]))
        hist.append(sum(x[3] for x in r))
        if len(hist) > 1 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]):
            break
        p = solve(sum(x[0] for x in r), sum(x[1] for x in r), sum(x[2] for x in r), scheme, one_sigma)
    return p, hist


def loglik(batches, p, pool):
    r = list(pool.map(e_step, [(b, p) for b in batches]))
    return sum(x[3] for x in r) / sum(x[4] for x in r)


# ----------------------------------------------------------------------------- smooth use of the fitted weights
def _ramp(d, cut, half):
    return np.clip((d - cut + half) / (2 * half), 0, 1)


def soft_params(O, B, holder, p: SitParams):
    """Weights and variance per offender, blended linearly within 2-3 ft of each cut-off, so that the
    expected position does not jump when a player crosses it. Away from the cut-offs this equals the fit."""
    if p.scheme != "full":
        s = situations(O, B, holder, p.scheme); return p.gamma[s], p.sigma2[s]
    d = np.linalg.norm(O - HOOP_RIGHT, axis=-1); a, b = _ramp(d, NEAR_FT, 2), _ramp(d, MID_FT, 2)
    z = np.stack([1 - a, a * (1 - b), a * b], -1); z /= z.sum(-1, keepdims=True)
    far = _ramp(np.linalg.norm(O - B[..., None, :], axis=-1), FAR_BALL_FT, 3)[..., None]
    deep = 1 - _ramp(np.linalg.norm(B - HOOP_RIGHT, axis=-1), BALL_DEEP_FT, 3)[..., None, None]
    off = np.concatenate([z * (1 - far) * (1 - deep), z * far * (1 - deep), z * (1 - far) * deep, z * far * deep], -1)
    on = (np.arange(5) == np.asarray(holder)[..., None])[..., None]
    w = np.concatenate([z * on, off * ~on], -1)
    return w @ p.gamma, w @ p.sigma2


def expected_position_soft(O, B, holder, post, p: SitParams):
    """-> EP (...,5,2) and the typical spread sigma (...,5) of each defender, averaged over his matchups."""
    g, v = soft_params(O, B, holder, p)
    mu = g[..., :1] * O + g[..., 1:2] * B[..., None, :] + g[..., 2:] * HOOP_RIGHT
    return np.einsum("...jk,...kc->...jc", post, mu), np.sqrt(np.einsum("...jk,...k->...j", post, v))
