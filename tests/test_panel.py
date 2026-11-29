import numpy as np
import pandas as pd

from ycbr.panel import build_panel, month_end


def test_flat_constant_curve_has_zero_excess_returns():
    idx = pd.date_range("2000-01-31", periods=40, freq="ME")
    g = pd.DataFrame({"BETA0": 4.0, "BETA1": 0.0, "BETA2": 0.0, "BETA3": 0.0, "TAU1": 2.0, "TAU2": -999.99}, index=idx)
    for n in range(1, 31):
        g[f"SVENY{n:02d}"] = 4.0
    p = build_panel(g)
    assert np.allclose(p.rx.dropna().to_numpy(), 0, atol=1e-12)
    assert np.allclose(p.rx1m.dropna().to_numpy(), 0, atol=1e-12)
    assert np.allclose(p.fwd.to_numpy(), 0.04)


def test_annual_excess_return_definition(gsw):
    p = build_panel(gsw)
    t, t12 = p.index[50], p.index[62]
    lp = lambda m, d: -p.zeros.loc[d, m] * m / 12          # noqa: E731
    want = lp(48, t12) - lp(60, t) - p.zeros.loc[t, 12]
    assert np.isclose(p.rx.loc[t, 5], want)
    assert p.rx.iloc[-12:].isna().all().all()               # not realised yet


def test_incomplete_last_month_is_dropped():
    idx = pd.to_datetime(["2026-09-30", "2026-10-30", "2026-11-20"])
    df = pd.DataFrame({"x": [1, 2, 3]}, index=idx)
    assert list(month_end(df, complete_only=True).index.month) == [9, 10]
    assert len(month_end(df)) == 3
