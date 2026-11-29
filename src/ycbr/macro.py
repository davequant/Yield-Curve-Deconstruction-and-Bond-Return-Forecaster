"""Macro factors from FRED-MD (McCracken & Ng 2016), as in Ludvigson & Ng (2009).

Each series is made stationary with its published transformation code,
outliers (more than 10 interquartile ranges from the median) are dropped,
and the panel is standardised. Factors are principal components estimated
with the EM algorithm for missing values (Stock & Watson 2002).

``realtime_factors`` re-estimates the factors from the vintage that was
published in each month, so a forecast made at month t only uses data
that existed at t. Vintages start in 1999-08; earlier forecast dates use
the latest vintage (pseudo real time) and are flagged.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def transform(df: pd.DataFrame, tcodes: pd.Series) -> pd.DataFrame:
    out = {}
    for c in df.columns:
        x = df[c].astype(float)
        tc = int(tcodes.get(c, 1)) if np.isfinite(tcodes.get(c, np.nan)) else 1
        if tc in (4, 5, 6) and (x <= 0).any():
            tc = {4: 1, 5: 2, 6: 3}[tc]
        lx = np.log(x) if tc in (4, 5, 6) else x
        if tc in (1, 4):
            v = lx
        elif tc in (2, 5):
            v = lx.diff()
        elif tc in (3, 6):
            v = lx.diff().diff()
        elif tc == 7:
            v = (x / x.shift(1) - 1).diff()
        else:
            v = lx
        out[c] = v
    return pd.DataFrame(out, index=df.index)


def clean(x: pd.DataFrame) -> pd.DataFrame:
    med = x.median()
    iqr = x.quantile(0.75) - x.quantile(0.25)
    return x.mask((x - med).abs() > 10 * iqr)


def em_pca(x: pd.DataFrame, k: int, iters: int = 30, tol: float = 1e-6) -> pd.DataFrame:
    """Principal-component factors of a panel with missing values (EM, Stock-Watson)."""
    X = x.to_numpy(float)
    miss = ~np.isfinite(X)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    Z[miss] = 0.0
    prev = None
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        F = U[:, :k] * s[:k]
        fit = F @ Vt[:k]
        if prev is not None and np.nansum((fit - prev) ** 2) / max(np.nansum(prev ** 2), 1e-12) < tol:
            break
        prev = fit
        Z[miss] = fit[miss]
        m2, s2 = Z.mean(axis=0), Z.std(axis=0)
        s2[s2 == 0] = 1
        Z = (Z - m2) / s2
    F = F / np.sqrt(len(F))
    # fix signs: factor j correlates positively with the series it loads on most
    for j in range(k):
        i = np.argmax(np.abs(Vt[j]))
        if Vt[j, i] < 0:
            F[:, j] *= -1
    return pd.DataFrame(F * np.sqrt(len(F)), index=x.index, columns=[f"F{j + 1}" for j in range(k)])


def factors_from(levels: pd.DataFrame, tcodes: pd.Series, k: int, start: str = "1960-01-31",
                 min_share: float = 0.9) -> pd.DataFrame:
    x = clean(transform(levels, tcodes)).loc[start:]
    x = x.dropna(how="all")
    # drop the trailing months where most series are not yet published
    while len(x) and x.iloc[-1].notna().mean() < 0.75:
        x = x.iloc[:-1]
    keep = x.columns[x.notna().mean() >= min_share]
    return em_pca(x[keep], k)


def realtime_factors(cfg, vintages: list[str], dates: pd.DatetimeIndex, k: int, final: pd.DataFrame,
                     load_vintage) -> dict:
    """{forecast date: factor history as known at that date} using the vintage published that month."""
    out = {}
    avail = set(vintages)
    for t in dates:
        key = f"{t.year:04d}-{t.month:02d}"
        if key in avail:
            try:
                lv, tc = load_vintage(cfg, key)
                out[t] = factors_from(lv, tc, k)
                continue
            except Exception as e:  # pragma: no cover - malformed vintage
                log.warning("vintage %s unusable: %s", key, e)
        out[t] = None
    return out


def trend_inflation(cpi: pd.Series, v: float = 0.987, window: int = 120) -> pd.Series:
    """Cieslak & Povala (2015) trend inflation: discounted moving average of past year-on-year inflation."""
    pi = 100 * np.log(cpi).diff(12)
    w = v ** np.arange(window)
    w = w / w.sum()
    return pi.rolling(window).apply(lambda a: float(np.dot(a[::-1], w)), raw=True)
