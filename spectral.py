import numpy as np
from scipy.linalg import eigh


def fit(Sh, Ch, k=None):
    # Solve Ch w = lam Sh w, sorted descending.
    d = Sh.shape[0]
    if k is None:
        lam, W = eigh(Ch, Sh)
    else:
        lam, W = eigh(Ch, Sh, subset_by_index=[d - k, d - 1])
    return lam[::-1], W[:, ::-1]


def influence_exact(m, Gam, lam, W, k, split=False):
    # Analytic data influence alpha_{i,jl} split into mean and augmentation terms.
    Wk, Wd = W[:, :k], W[:, k:]
    u, z = m @ Wk, m @ Wd
    g = Wk.T[None] @ Gam @ Wd[None]
    den = (lam[:k][:, None] - lam[k:][None, :])[None]
    mean = (1 - lam[:k])[None, :, None] * u[:, :, None] * z[:, None, :] / den
    aug = -lam[:k][None, :, None] * g / den
    return (mean, aug) if split else mean + aug


class Probe:
    """Least-squares linear probe evaluated from covariance Se and cross-covariance Ce."""

    def __init__(self, Se, Ce):
        self.Se, self.Ce = Se, Ce
        self.b2 = float(np.trace(Ce.T @ np.linalg.solve(Se, Ce)))

    def excess(self, Wk):
        A = Wk.T @ self.Ce
        return self.b2 - float(np.trace(A.T @ np.linalg.solve(Wk.T @ self.Se @ Wk, A)))

    def grad_parts(self, W, k):
        # Optimal probe weights a on kept features and residual covariances rho on discarded ones.
        Wk, Wd = W[:, :k], W[:, k:]
        a = np.linalg.solve(Wk.T @ self.Se @ Wk, Wk.T @ self.Ce)
        rho = Wd.T @ (self.Ce - self.Se @ Wk @ a)
        return a, rho


def loo_values(S, P, probe, k):
    n = len(S)
    Sh, Ch = S.mean(0), P.mean(0)
    _, W = fit(Sh, Ch, k)
    R0 = probe.excess(W)
    v = np.empty(n)
    for i in range(n):
        _, Wi = fit((n * Sh - S[i]) / (n - 1), (n * Ch - P[i]) / (n - 1), k)
        v[i] = probe.excess(Wi) - R0
    return v, R0


def greedy_curate(S, P, probe, k, m, rounds=5):
    keep = np.arange(len(S))
    sizes = np.diff(np.linspace(0, m, rounds + 1).astype(int))
    for c in sizes:
        v, _ = loo_values(S[keep], P[keep], probe, k)
        keep = np.setdiff1d(keep, keep[np.argsort(v)[:c]])
    _, W = fit(S[keep].mean(0), P[keep].mean(0), k)
    return probe.excess(W), keep
