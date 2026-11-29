import numpy as np
import pandas as pd

from ycbr.acm import fit_acm, term_premium
from ycbr.stats import clark_west, deflated_sharpe, holm, ols_fit, r2_oos
from ycbr.strategy import run_timing


def test_acm_prices_the_curve_it_was_fitted_on(inputs):
    z = inputs.panel.zeros.iloc[:, :120]
    m = fit_acm(z, 3)
    X = m.state(z)
    fit = m.yields(X, [24, 60, 120])
    obs = z[[24, 60, 120]].to_numpy() * 100
    assert np.abs(fit - obs).mean() < 0.10                      # within 10 bp on average
    tp = term_premium(m, z)
    assert np.allclose(tp.fit10 - tp.rn10, tp.tp10)


def test_r2_and_clark_west():
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    a = 0.5 * x + rng.normal(size=600)
    good, bench = 0.5 * x, np.zeros(600)
    assert r2_oos(a, good, bench) > 0.1
    t, p = clark_west(a, good, bench, lags=0)
    assert p < 0.01
    assert r2_oos(a, bench, bench) == 0


def test_holm_and_ols():
    p = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(p[:3], [0.03, 0.06, 0.06]) and np.isnan(p[3])
    X = np.arange(50.0)
    r = ols_fit(2 + 3 * X, X, lags=2)
    assert np.allclose(r["beta"], [2, 3]) and r["r2"] > 0.999


def test_deflated_sharpe_falls_with_more_trials():
    one = deflated_sharpe(0.1, 400, 0, 3, [0.1])
    many = deflated_sharpe(0.1, 400, 0, 3, list(np.linspace(-0.1, 0.1, 50)))
    assert many < one


def test_timing_weights_are_clipped_and_costed():
    idx = pd.date_range("2000-01-31", periods=5, freq="ME")
    mu = pd.Series([1.0, -1.0, 0.0, 0.001, 0.001], idx)
    r = run_timing(mu, pd.Series(0.01, idx), pd.Series(0.0004, idx), 5, -1, 2, 10)
    assert r.w.max() == 2 and r.w.min() == -1
    assert np.isclose(r.net.iloc[1], r.gross.iloc[1] - 3 * 10e-4)
