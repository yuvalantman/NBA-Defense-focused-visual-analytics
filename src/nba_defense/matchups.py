"""Defensive matchups: the hidden Markov model of Franks et al. (2015), EM re-derived.

Model (per defender j, independently):
  hidden state I_t in {0..4}: the offender guarded at time t
  canonical position  mu_tk = g_o * O_tk + g_b * B_t + g_h * H,   g_o + g_b + g_h = 1
  emission            D_tj | I_t = k  ~  N(mu_tk, sigma2 * I_2)
  transition          P(stay) = rho,  P(switch to each other offender) = (1 - rho) / 4
  initial             uniform

EM (re-derived from the complete-data log-likelihood, not copied from the paper):
  E-step : scaled forward-backward -> posteriors w_tk and expected stay / switch counts S, C
  M-step : substitute g_h = 1 - g_o - g_b, so  D - H = g_o (O_k - H) + g_b (B - H) + noise.
           (g_o, g_b) = weighted least squares (2 x 2 normal equations, weights w_tk, x and y stacked)
           sigma2     = sum w ||D - mu||^2 / (2 sum w)
           rho        = S / (S + C)          (maximises S log rho + C log((1 - rho) / 4))

Sequences of different length are padded and masked so all possessions run in one batch.
Coordinates must be normalised so the offense attacks H.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

K = 5
FRANKS_GAMMA = (0.62, 0.11, 0.27)  # [offender, ball, hoop], Franks et al. (2015)


@dataclass
class Params:
    gamma: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.25, 0.25]))
    sigma2: float = 5.0
    rho: float = 0.9


@dataclass
class Batch:
    O: np.ndarray     # (N, T, 5, 2) offenders
    B: np.ndarray     # (N, T, 2) ball
    D: np.ndarray     # (N, T, 5, 2) defenders
    mask: np.ndarray  # (N, T) True where the frame exists
    H: np.ndarray     # (2,) hoop

    @staticmethod
    def from_sequences(seqs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], hoop) -> "Batch":
        n, tmax = len(seqs), max(len(s[0]) for s in seqs)
        O = np.zeros((n, tmax, K, 2)); D = np.zeros((n, tmax, K, 2)); B = np.zeros((n, tmax, 2))
        m = np.zeros((n, tmax), bool)
        for i, (o, b, d) in enumerate(seqs):
            t = len(o)
            O[i, :t], B[i, :t], D[i, :t], m[i, :t] = o, b, d, True
        return Batch(O, B, D, m, np.asarray(hoop, float))


def canonical(O, B, H, gamma):
    """mu[..., k, :] for every offender k."""
    go, gb, gh = gamma
    return go * O + gb * B[..., None, :] + gh * H


def log_emission(batch: Batch, p: Params) -> np.ndarray:
    """(N, T, J=5 defenders, K=5 offenders) log density."""
    mu = canonical(batch.O, batch.B, batch.H, p.gamma)                 # N,T,K,2
    diff = batch.D[:, :, :, None, :] - mu[:, :, None, :, :]            # N,T,J,K,2
    sq = (diff ** 2).sum(-1)
    return -sq / (2 * p.sigma2) - np.log(2 * np.pi * p.sigma2)


def forward_backward(logE: np.ndarray, mask: np.ndarray, rho: float):
    """Scaled forward-backward. Returns posteriors (N,T,J,K), expected stays S, switches C, loglik."""
    N, T, J, Kk = logE.shape
    A = np.full((Kk, Kk), (1 - rho) / (Kk - 1)); np.fill_diagonal(A, rho)
    mx = logE.max(-1, keepdims=True)
    E = np.exp(logE - mx)                                              # scaled emissions
    alpha = np.zeros_like(E); c = np.ones((N, T, J))
    a = E[:, 0] / Kk
    c[:, 0] = a.sum(-1); alpha[:, 0] = a / c[:, 0, :, None]
    for t in range(1, T):
        a = (alpha[:, t - 1] @ A) * E[:, t]
        live = mask[:, t][:, None, None]
        a = np.where(live, a, alpha[:, t - 1])                         # padded steps: carry over
        c[:, t] = np.where(mask[:, t][:, None], a.sum(-1), 1.0)
        alpha[:, t] = a / c[:, t, :, None]
    beta = np.ones_like(E)
    S = C = 0.0
    for t in range(T - 2, -1, -1):
        live = mask[:, t + 1][:, None, None]
        nb = (E[:, t + 1] * beta[:, t + 1]) / c[:, t + 1, :, None]
        b = nb @ A.T
        beta[:, t] = np.where(live, b, beta[:, t + 1])
        # expected transitions t -> t+1:  xi_kk' = alpha_t(k) A_kk' E_t+1(k') beta_t+1(k') / c_t+1
        xi_diag = alpha[:, t] * rho * nb                               # stay
        tot = alpha[:, t][..., :, None] * A * nb[..., None, :]
        w = live[..., 0]
        S += (xi_diag.sum(-1) * w).sum()
        C += ((tot.sum((-1, -2)) - xi_diag.sum(-1)) * w).sum()
    post = alpha * beta
    post /= post.sum(-1, keepdims=True)
    ll = ((np.log(c) + mx[..., 0]) * mask[..., None]).sum()
    return post, S, C, ll


def forward_backward_cover(logE: np.ndarray, mask: np.ndarray, rho: float, price: float) -> np.ndarray:
    """Matchup probabilities when the five defenders are solved together (our addition to Franks' model).

    Same emissions and transitions as Franks, but every moment is multiplied by exp(-price * number of offenders
    nobody guards). price = 0 gives Franks' model exactly; a very large price forces one defender per offender.
    Exact forward-backward over the 5^5 = 3,125 joint assignments. The price is not learned by EM: it is chosen by
    how well the defender who ends up closest to a shooter was already assigned to him in the 2 s before the shot.
    logE (N, T, 5, 5) -> probabilities (N, T, 5, 5)."""
    N, Tn = logE.shape[:2]; one = (1,) * 5; ax = range(1, 6)
    grid = np.stack(np.meshgrid(*[np.arange(5)] * 5, indexing="ij"), -1); left = 5 - sum((grid == k).any(-1) for k in range(5))
    phi = np.exp(-price * left).astype(np.float32); E = np.exp(logE - logE.max(-1, keepdims=True)).astype(np.float32)
    s = np.float32((1 - rho) / 4); r = np.float32(rho - (1 - rho) / 4)

    def emit(t):
        x = E[:, t, 0]
        for j in range(1, 5):
            x = x[..., None] * E[:, t, j].reshape((N,) + (1,) * j + (5,))
        return x * phi

    def move(x):                                                       # every defender stays or switches on his own
        for a in ax:
            x = r * x + s * x.sum(a, keepdims=True)
        return x

    def norm(x):
        return x / x.reshape(N, -1).sum(1).reshape((N,) + one)
    alpha = np.empty((Tn, N) + (5,) * 5, np.float32); alpha[0] = norm(emit(0))
    for t in range(1, Tn):
        alpha[t] = np.where(mask[:, t].reshape((N,) + one), norm(move(alpha[t - 1]) * emit(t)), alpha[t - 1])
    beta = np.ones((N,) + (5,) * 5, np.float32); w = np.zeros((N, Tn, 5, 5))
    for t in range(Tn - 1, -1, -1):
        if t < Tn - 1:
            beta = np.where(mask[:, t + 1].reshape((N,) + one), norm(move(emit(t + 1) * beta)), beta)
        q = norm(alpha[t] * beta)
        for j in range(5):
            w[:, t, j] = q.sum(tuple(a for a in ax if a != j + 1))
    return w / w.sum(-1, keepdims=True)


def m_step(batch: Batch, w: np.ndarray, S: float, C: float) -> Params:
    H = batch.H
    y = batch.D[:, :, :, None, :] - H                                  # N,T,J,1,2
    x1 = (batch.O - H)[:, :, None, :, :]                               # N,T,1,K,2
    x2 = (batch.B - H)[:, :, None, None, :]                            # N,T,1,1,2
    ww = (w * batch.mask[..., None, None])[..., None]                  # N,T,J,K,1
    a11 = (ww * x1 * x1).sum(); a12 = (ww * x1 * x2).sum(); a22 = (ww * x2 * x2).sum()
    b1 = (ww * x1 * y).sum(); b2 = (ww * x2 * y).sum()
    go, gb = np.linalg.solve([[a11, a12], [a12, a22]], [b1, b2])
    gamma = np.array([go, gb, 1 - go - gb])
    resid = y - go * x1 - gb * x2
    sigma2 = float((ww * resid ** 2).sum() / (2 * ww.sum()))
    return Params(gamma, sigma2, float(S / (S + C)))


def fit(batch: Batch, p: Params | None = None, max_iter: int = 100, tol: float = 1e-6,
        fix_gamma: bool = False, verbose: bool = False):
    p = p or Params()
    hist = []
    for it in range(max_iter):
        post, S, C, ll = forward_backward(log_emission(batch, p), batch.mask, p.rho)
        hist.append(ll)
        new = m_step(batch, post, S, C)
        if fix_gamma:
            new.gamma = p.gamma
        if verbose:
            print(it, round(ll, 1), np.round(new.gamma, 4), round(new.sigma2, 3), round(new.rho, 5))
        done = it > 0 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2])
        p = new
        if done:
            break
    post, S, C, ll = forward_backward(log_emission(batch, p), batch.mask, p.rho)
    hist.append(ll)
    return p, post, hist


def nearest_offender(batch: Batch) -> np.ndarray:
    """Baseline: each defender guards the closest offender. (N, T, J)"""
    d = np.linalg.norm(batch.D[:, :, :, None, :] - batch.O[:, :, None, :, :], axis=-1)
    return d.argmin(-1)


# ----------------------------------------------------------------------------- synthetic data
def simulate(n_seq=200, T=60, gamma=FRANKS_GAMMA, sigma2=4.0, rho=0.95, seed=0):
    """Synthetic possessions with known matchups, for testing the EM."""
    rng = np.random.default_rng(seed)
    H = np.array([88.75, 25.0])
    seqs, truth = [], []
    for _ in range(n_seq):
        o = np.empty((T, K, 2)); o[0] = rng.uniform([50, 3], [92, 47], (K, 2))
        for t in range(1, T):
            o[t] = np.clip(o[t - 1] + rng.normal(0, 0.6, (K, 2)), [48, 1], [93, 49])
        holder = np.repeat(rng.integers(0, K, T // 10 + 1), 10)[:T]
        b = o[np.arange(T), holder] + rng.normal(0, 0.5, (T, 2))
        z = np.empty((T, K), int); z[0] = rng.permutation(K)
        for t in range(1, T):
            sw = rng.random(K) > rho
            z[t] = np.where(sw, (z[t - 1] + rng.integers(1, K, K)) % K, z[t - 1])
        mu = gamma[0] * o[np.arange(T)[:, None], z] + gamma[1] * b[:, None] + gamma[2] * H
        d = mu + rng.normal(0, np.sqrt(sigma2), mu.shape)
        seqs.append((o, b, d)); truth.append(z)
    return Batch.from_sequences(seqs, H), np.stack(truth)
