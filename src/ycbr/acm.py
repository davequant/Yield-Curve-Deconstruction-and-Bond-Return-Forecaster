"""Adrian, Crump & Moench (2013) affine term structure model, estimated by three-step OLS.

Monthly data. State X_t = first K principal components of zero yields at
3, 6, ..., 120 months. Steps:

1. VAR(1):            X_t+1 = mu + Phi X_t + v_t+1,  Sigma = cov(v)
2. Excess returns:    rx(n-1)_t+1 = a_n + beta_n' v_t+1 + c_n' X_t + e
3. Prices of risk:    lambda0, lambda1 from the cross-section of (a, beta, c)

Bond prices then follow the recursions in ACM eq. (13)-(14). The term premium
is the fitted yield minus the risk-neutral yield (lambda = 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .stats import pca

RX_MATS = np.arange(6, 121, 6)          # maturities (months) of the bonds whose returns identify prices of risk
PC_MATS = np.arange(3, 121, 3)


@dataclass
class ACM:
    mu: np.ndarray
    Phi: np.ndarray
    Sigma: np.ndarray
    sigma2: float
    lam0: np.ndarray
    lam1: np.ndarray
    delta0: float
    delta1: np.ndarray
    load: np.ndarray
    mean: np.ndarray

    def state(self, zeros: pd.DataFrame) -> np.ndarray:
        Y = zeros[list(PC_MATS)].to_numpy(float) * 100
        return (Y - self.mean) @ self.load

    def coefs(self, nmax: int = 120, risk_neutral: bool = False):
        K = len(self.mu)
        lam0 = np.zeros(K) if risk_neutral else self.lam0
        lam1 = np.zeros((K, K)) if risk_neutral else self.lam1
        A = np.zeros(nmax + 1)
        B = np.zeros((nmax + 1, K))
        for n in range(1, nmax + 1):
            b = B[n - 1]
            A[n] = A[n - 1] + b @ (self.mu - lam0) + 0.5 * (b @ self.Sigma @ b + self.sigma2) - self.delta0
            B[n] = b @ (self.Phi - lam1) - self.delta1
        return A, B

    def yields(self, X: np.ndarray, months, risk_neutral: bool = False) -> np.ndarray:
        """Model zero yields in percent per year."""
        A, B = self.coefs(int(max(months)), risk_neutral)
        m = np.asarray(months)
        logp = A[m][None, :] + X @ B[m].T
        return -logp / m[None, :] * 1200

    def expected_logprice(self, X_t: np.ndarray, n: int, h: int) -> float:
        """E_t[log P(n)_t+h] under the physical measure (with the VAR's Jensen term)."""
        A, B = self.coefs(max(n, 1))
        K = len(self.mu)
        m = X_t.copy()
        V = np.zeros((K, K))
        for _ in range(h):
            m = self.mu + self.Phi @ m
            V = self.Phi @ V @ self.Phi.T + self.Sigma
        b = B[n]
        return float(A[n] + b @ m + 0.5 * b @ V @ b) if n > 0 else 0.0


def fit_acm(zeros: pd.DataFrame, K: int = 5) -> ACM:
    """Estimate ACM on a month-end panel of zero yields (decimal) with columns in months 1..120."""
    Z = zeros[sorted(set(PC_MATS) | set(RX_MATS) | set(RX_MATS - 1) | {1})].dropna()
    Y = Z[list(PC_MATS)].to_numpy(float) * 100            # percent, like ACM
    X, load, mean, _ = pca(Y, K)
    logp = -Z.to_numpy(float) * (Z.columns.to_numpy(float) / 12.0)[None, :]
    col = {m: i for i, m in enumerate(Z.columns)}
    r = Z[1].to_numpy(float) / 12.0                       # one-month log short rate
    T = len(X)
    # 1. VAR(1)
    W = np.column_stack([np.ones(T - 1), X[:-1]])
    coef = np.linalg.lstsq(W, X[1:], rcond=None)[0]
    mu, Phi = coef[0], coef[1:].T
    V = X[1:] - W @ coef
    Sigma = V.T @ V / (T - 1)
    # 2. excess-return regressions
    rx = np.column_stack([logp[1:, col[n - 1]] - logp[:-1, col[n]] - r[:-1] for n in RX_MATS])   # T-1 x N
    Rg = np.column_stack([np.ones(T - 1), V, X[:-1]])
    G = np.linalg.lstsq(Rg, rx, rcond=None)[0]           # (1+2K) x N
    a, beta, c = G[0], G[1:K + 1], G[K + 1:]             # beta, c: K x N
    E = rx - Rg @ G
    sigma2 = float((E ** 2).sum() / E.size)
    # 3. prices of risk
    Bstar = np.array([np.outer(beta[:, i], beta[:, i]).ravel() for i in range(beta.shape[1])])   # N x K^2
    bbinv = np.linalg.inv(beta @ beta.T)
    lam0 = bbinv @ beta @ (a + 0.5 * (Bstar @ Sigma.ravel() + sigma2))
    lam1 = bbinv @ beta @ c.T
    # short rate
    d = np.linalg.lstsq(np.column_stack([np.ones(T), X]), r, rcond=None)[0]
    return ACM(mu, Phi, Sigma, sigma2, lam0, lam1, float(d[0]), d[1:], load, mean)


def term_premium(model: ACM, zeros: pd.DataFrame, months=(24, 60, 120)) -> pd.DataFrame:
    Z = zeros.dropna(subset=list(PC_MATS))
    X = model.state(Z)
    fit = model.yields(X, months)
    rn = model.yields(X, months, risk_neutral=True)
    cols = {}
    for i, m in enumerate(months):
        cols[f"fit{m // 12}"] = fit[:, i]
        cols[f"rn{m // 12}"] = rn[:, i]
        cols[f"tp{m // 12}"] = fit[:, i] - rn[:, i]
    return pd.DataFrame(cols, index=Z.index)
