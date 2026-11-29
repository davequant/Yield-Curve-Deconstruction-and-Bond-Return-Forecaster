"""Nelson-Siegel / Svensson curves: pricing from parameters and fitting to par yields.

Conventions: maturities in years, yields continuously compounded in percent
(as the Fed publishes GSW), unless a function says otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def _l1(n, tau):
    x = np.asarray(n, float) / tau
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(x > 1e-8, (1 - np.exp(-x)) / x, 1 - x / 2)
    return v


def ns_loadings(n, tau):
    """Nelson-Siegel level, slope and curvature loadings at maturities n (years)."""
    a = _l1(n, tau)
    return np.column_stack([np.ones_like(a), a, a - np.exp(-np.asarray(n, float) / tau)])


def svensson_yield(n, b0, b1, b2, b3, t1, t2):
    """Svensson zero yield (percent). If tau2 is missing (GSW uses -999.99), it reduces to Nelson-Siegel."""
    n = np.asarray(n, float)
    y = b0 + b1 * _l1(n, t1) + b2 * (_l1(n, t1) - np.exp(-n / t1))
    if np.isfinite(t2) and t2 > 0 and b3 != 0:
        y = y + b3 * (_l1(n, t2) - np.exp(-n / t2))
    return y


def svensson_forward(n, b0, b1, b2, b3, t1, t2):
    n = np.asarray(n, float)
    f = b0 + b1 * np.exp(-n / t1) + b2 * (n / t1) * np.exp(-n / t1)
    if np.isfinite(t2) and t2 > 0 and b3 != 0:
        f = f + b3 * (n / t2) * np.exp(-n / t2)
    return f


def zero_panel(params: pd.DataFrame, months: np.ndarray, max_years: pd.Series | None = None) -> pd.DataFrame:
    """Zero yields (decimal, continuously compounded, annual) for each row of GSW parameters.

    ``max_years`` caps each date at the longest maturity the Fed fitted (longer ones are NaN):
    GSW do not publish yields beyond the longest bond in their sample.
    """
    n = np.asarray(months, float) / 12.0
    P = params[["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]].to_numpy(float)
    b0, b1, b2, b3, t1, t2 = (P[:, [i]] for i in range(6))
    l1 = _l1(n[None, :], t1)
    y = b0 + b1 * l1 + b2 * (l1 - np.exp(-n[None, :] / t1))
    ok2 = (t2 > 0) & np.isfinite(t2) & (b3 != 0)
    t2s = np.where(ok2, t2, 1.0)
    l2 = _l1(n[None, :], t2s)
    y = y + np.where(ok2, b3 * (l2 - np.exp(-n[None, :] / t2s)), 0.0)
    out = pd.DataFrame(y / 100.0, index=params.index, columns=list(months))
    if max_years is not None:
        mask = n[None, :] > max_years.to_numpy(float)[:, None] + 1e-9
        out = out.mask(mask)
    return out


def gsw_max_years(gsw: pd.DataFrame) -> pd.Series:
    cols = [c for c in gsw.columns if c.startswith("SVENY")]
    yrs = np.array([int(c[5:]) for c in cols])
    have = gsw[cols].notna().to_numpy()
    return pd.Series(np.where(have.any(axis=1), (have * yrs).max(axis=1), 0), index=gsw.index)


# ----------------------------------------------------------------------------- fitting to par yields

def par_yields_from_zero(zfun, maturities, freq: int = 2) -> np.ndarray:
    """Par yields (percent, semi-annual bond-equivalent) implied by a zero curve function zfun(n) -> percent."""
    out = []
    for T in np.atleast_1d(maturities):
        if T <= 1.0:  # bills: money-market style, quoted on a bond-equivalent basis
            d = np.exp(-zfun(np.array([T]))[0] / 100 * T)
            out.append(100 * (1 / d - 1) / T)
            continue
        t = np.arange(T, 0, -1 / freq)[::-1]
        d = np.exp(-zfun(t) / 100 * t)
        out.append(100 * freq * (1 - d[-1]) / d.sum())
    return np.array(out)


def fit_svensson_par(maturities, par, x0=None, svensson: bool = True):
    """Fit Svensson (or Nelson-Siegel) to observed par yields. Returns (params, fitted par yields)."""
    m, py = np.asarray(maturities, float), np.asarray(par, float)
    ok = np.isfinite(py)
    m, py = m[ok], py[ok]
    if x0 is None:
        x0 = [py[-1], py[0] - py[-1], 0.0, 0.0, 1.5, 8.0]

    def zf(x):
        b3, t2 = (x[3], x[5]) if svensson else (0.0, np.nan)
        return lambda n: svensson_yield(n, x[0], x[1], x[2], b3, x[4], t2)

    def resid(x):
        return par_yields_from_zero(zf(x), m) - py

    lb = [0.0, -20, -30, -30, 0.1, 5.0]      # tau ranges keep the two humps apart (as in GSW)
    ub = [20.0, 20, 30, 30, 5.0, 30.0]
    x = np.clip(np.array(x0, float), np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    if not svensson:
        x, lb, ub = x[[0, 1, 2, 4]], [lb[i] for i in (0, 1, 2, 4)], [ub[i] for i in (0, 1, 2, 4)]

        def resid4(z):
            return resid(np.array([z[0], z[1], z[2], 0.0, z[3], 10.0]))

        r = least_squares(resid4, x, bounds=(lb, ub))
        p = np.array([r.x[0], r.x[1], r.x[2], 0.0, r.x[3], np.nan])
    else:
        best = None
        for t1, t2 in ((x[4], x[5]), (1.0, 10.0), (3.0, 15.0), (0.5, 6.0)):
            start = x.copy()
            start[4], start[5] = t1, t2
            r = least_squares(resid, start, bounds=(lb, ub))
            if best is None or r.cost < best.cost:
                best = r
        p = best.x
    fitted = par_yields_from_zero(zf(p) if svensson else
                                  (lambda n: svensson_yield(n, p[0], p[1], p[2], 0.0, p[4], np.nan)), m)
    return p, pd.Series(fitted, index=m)


def ns_factors(yields: pd.DataFrame, months, lam: float = 0.0609) -> pd.DataFrame:
    """Diebold-Li (2006) level, slope, curvature by cross-sectional OLS with fixed lambda (months)."""
    m = np.asarray(months, float)
    a = (1 - np.exp(-lam * m)) / (lam * m)
    X = np.column_stack([np.ones_like(m), a, a - np.exp(-lam * m)])
    Y = yields[list(months)].to_numpy(float)
    ok = np.isfinite(Y).all(axis=1)
    beta = np.full((len(Y), 3), np.nan)
    beta[ok] = np.linalg.lstsq(X, Y[ok].T, rcond=None)[0].T
    return pd.DataFrame(beta, index=yields.index, columns=["level", "slope", "curvature"])


def ns_yields(factors: np.ndarray, months, lam: float = 0.0609) -> np.ndarray:
    m = np.asarray(months, float)
    a = (1 - np.exp(-lam * m)) / (lam * m)
    X = np.column_stack([np.ones_like(m), a, a - np.exp(-lam * m)])
    return np.atleast_2d(factors) @ X.T
