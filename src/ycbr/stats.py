"""Small, dependency-free econometrics: OLS, Newey-West, out-of-sample tests, deflated Sharpe."""

from __future__ import annotations

import numpy as np
from scipy import stats as st


def add_const(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    return np.column_stack([np.ones(len(X)), X])


def ols(y: np.ndarray, X: np.ndarray, const: bool = True) -> np.ndarray:
    Z = add_const(X) if const else np.asarray(X, float)
    return np.linalg.lstsq(Z, y, rcond=None)[0]


def predict(beta: np.ndarray, X: np.ndarray, const: bool = True) -> np.ndarray:
    Z = add_const(X) if const else np.asarray(X, float)
    return Z @ beta


def nw_cov(Z: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett) covariance of OLS coefficients."""
    T = len(e)
    u = Z * e[:, None]
    S = u.T @ u / T
    for j in range(1, lags + 1):
        w = 1 - j / (lags + 1)
        G = u[j:].T @ u[:-j] / T
        S += w * (G + G.T)
    Q = np.linalg.inv(Z.T @ Z / T)
    return Q @ S @ Q / T


def ols_fit(y, X, lags: int = 12, const: bool = True) -> dict:
    """OLS with Newey-West t-stats and R-squared."""
    y = np.asarray(y, float)
    Z = add_const(X) if const else np.asarray(X, float)
    ok = np.isfinite(y) & np.isfinite(Z).all(axis=1)
    y, Z = y[ok], Z[ok]
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    e = y - Z @ b
    V = nw_cov(Z, e, lags)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return {"beta": b, "t": b / np.sqrt(np.diag(V)), "r2": float(r2), "n": int(len(y)), "resid": e}


def nw_mean_t(x: np.ndarray, lags: int) -> tuple[float, float]:
    """Mean of x, and its Newey-West t-statistic."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 3:
        return float("nan"), float("nan")
    d = x - x.mean()
    s = d @ d / T
    for j in range(1, min(lags, T - 1) + 1):
        s += 2 * (1 - j / (lags + 1)) * (d[j:] @ d[:-j]) / T
    return float(x.mean()), float(x.mean() / np.sqrt(max(s, 1e-300) / T))


def r2_oos(actual, model, bench) -> float:
    """Campbell-Thompson out-of-sample R-squared against a benchmark forecast (the historical mean)."""
    a, m, b = (np.asarray(v, float) for v in (actual, model, bench))
    ok = np.isfinite(a) & np.isfinite(m) & np.isfinite(b)
    return float(1 - ((a[ok] - m[ok]) ** 2).sum() / ((a[ok] - b[ok]) ** 2).sum())


def clark_west(actual, model, bench, lags: int = 12) -> tuple[float, float]:
    """Clark-West (2007) MSPE-adjusted test that the model beats a nested benchmark. One-sided p-value."""
    a, m, b = (np.asarray(v, float) for v in (actual, model, bench))
    ok = np.isfinite(a) & np.isfinite(m) & np.isfinite(b)
    a, m, b = a[ok], m[ok], b[ok]
    f = (a - b) ** 2 - ((a - m) ** 2 - (b - m) ** 2)
    _, t = nw_mean_t(f, lags)
    return float(t), float(1 - st.norm.cdf(t))


def diebold_mariano(actual, model, bench, lags: int = 12) -> tuple[float, float]:
    """Diebold-Mariano test of equal squared error; positive t = model better. Two-sided p-value."""
    a, m, b = (np.asarray(v, float) for v in (actual, model, bench))
    ok = np.isfinite(a) & np.isfinite(m) & np.isfinite(b)
    d = (a[ok] - b[ok]) ** 2 - (a[ok] - m[ok]) ** 2
    _, t = nw_mean_t(d, lags)
    return float(t), float(2 * (1 - st.norm.cdf(abs(t))))


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaNs ignored)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k])
        out[k] = min(1.0, run)
    return out


def sharpe(x, periods: int = 12) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1) if len(x) > 2 else np.nan
    return float(np.sqrt(periods) * x.mean() / sd) if sd and sd > 0 else float("nan")


def deflated_sharpe(sr_periodic: float, n_obs: int, skew: float, kurt: float, sr_trials) -> float:
    """Bailey & Lopez de Prado (2014) deflated Sharpe ratio; Sharpe ratios per period (not annualised)."""
    trials = np.asarray([s for s in sr_trials if np.isfinite(s)], float)
    N = max(len(trials), 1)
    var = trials.var(ddof=1) if N > 1 else 0.0
    g = 0.5772156649
    emax = np.sqrt(var) * ((1 - g) * st.norm.ppf(1 - 1 / N) + g * st.norm.ppf(1 - 1 / (N * np.e))) if N > 1 else 0.0
    den = np.sqrt(max(1e-12, 1 - skew * sr_periodic + (kurt - 1) / 4 * sr_periodic ** 2))
    return float(st.norm.cdf((sr_periodic - emax) * np.sqrt(n_obs - 1) / den))


def pca(X: np.ndarray, k: int):
    """Principal components of the columns of X (demeaned). Returns (scores, loadings, mean, explained share)."""
    mu = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    load = Vt[:k].T
    # sign convention: level loads positively on average, slope rises with maturity
    for j in range(k):
        if (j == 0 and load[:, j].sum() < 0) or (j == 1 and load[-1, j] - load[0, j] < 0) or \
                (j == 2 and load[len(load) // 2, j] < 0):
            load[:, j] *= -1
    return (X - mu) @ load, load, mu, (s ** 2 / (s ** 2).sum())[:k]
