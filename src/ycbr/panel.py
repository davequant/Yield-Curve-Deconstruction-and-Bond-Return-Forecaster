"""The monthly research panel: zero yields, forwards and bond excess returns.

All built from the Fed's GSW Svensson parameters at each month end, so any
maturity can be priced. Notation follows Cochrane & Piazzesi (2005), with
maturities n in years and log prices p(n) = -n y(n):

    forward     f(n)_t     = p(n-1)_t - p(n)_t
    annual rx   rx(n)_t+12 = p(n-1)_t+12 - p(n)_t - y(1)_t
    monthly rx  r(n)_t+1   = p(n - 1/12)_t+1 - p(n)_t - y(1/12)_t / 12

``rx`` is stored at the FORECAST date t (when the bond is bought), so the row
for t is only known 12 months later. The out-of-sample engine masks it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .curve import gsw_max_years, zero_panel


@dataclass
class Panel:
    zeros: pd.DataFrame      # month-end zero yields (decimal), columns = maturity in months
    fwd: pd.DataFrame        # one-year forwards f(1..10)
    rx: pd.DataFrame         # annual excess returns at forecast date, columns = years
    rx1m: pd.DataFrame       # monthly excess returns at forecast date, columns = years
    y1m: pd.Series           # 1-month zero yield (decimal, annual)

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.zeros.index

    def yields_years(self, years) -> pd.DataFrame:
        return self.zeros[[12 * int(n) for n in years]].set_axis(list(years), axis=1)


MONTHS = np.arange(1, 361)


def month_end(df: pd.DataFrame, complete_only: bool = False) -> pd.DataFrame:
    """Last observation of each month, labelled with the calendar month end.

    With ``complete_only`` the final month is dropped unless its last observation falls in the last
    three business days of the month, so a half-finished month is never treated as a month end.
    """
    out = df.groupby(df.index.to_period("M")).tail(1).copy()
    last = out.index[-1] if len(out) else None
    out.index = out.index.to_period("M").to_timestamp("M")
    if complete_only and last is not None and last + pd.offsets.BDay(3) <= out.index[-1]:
        out = out.iloc[:-1]
    return out


def build_panel(gsw: pd.DataFrame, max_n: int = 10, horizon: int = 12) -> Panel:
    m = month_end(gsw, complete_only=True)
    z = zero_panel(m, MONTHS, gsw_max_years(m))
    p = -z.mul(MONTHS / 12.0, axis=1)                          # log prices
    yrs = np.arange(1, max_n + 1)
    fwd = pd.DataFrame({n: p[12 * (n - 1)] - p[12 * n] if n > 1 else -p[12] for n in yrs})
    rx = pd.DataFrame({n: p[12 * (n - 1)].shift(-horizon) - p[12 * n] + p[12] for n in yrs if n >= 2})
    rx1m = pd.DataFrame({n: p[12 * n - 1].shift(-1) - p[12 * n] + p[1] for n in list(yrs) + [20, 30]
                         if 12 * n <= MONTHS[-1]})
    return Panel(zeros=z, fwd=fwd, rx=rx, rx1m=rx1m, y1m=z[1])


def daily_zeros(gsw: pd.DataFrame, years=(2, 5, 10)) -> pd.DataFrame:
    """Daily zero yields (percent) at whole-year maturities, from the published GSW columns."""
    cols = {n: f"SVENY{int(n):02d}" for n in years}
    return gsw[list(cols.values())].set_axis(list(years), axis=1).dropna()


def realized_annual_from_monthly(rx1m: pd.Series) -> pd.Series:
    """Sum of 12 monthly excess returns starting at each date (for checks)."""
    return rx1m[::-1].rolling(12).sum()[::-1]
