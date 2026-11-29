import numpy as np

from ycbr.curve import fit_svensson_par, ns_factors, ns_yields, par_yields_from_zero, svensson_yield, zero_panel


def test_svensson_reduces_to_nelson_siegel():
    n = np.array([0.5, 2, 10])
    a = svensson_yield(n, 5, -1, 2, 0.0, 1.5, np.nan)
    b = svensson_yield(n, 5, -1, 2, 3.0, 1.5, -999.99)
    assert np.allclose(a, b)
    assert np.isclose(svensson_yield(np.array([1e-9]), 5, -1, 2, 0, 1.5, np.nan)[0], 4.0, atol=1e-6)


def test_flat_curve_par_yield_is_the_semiannual_rate():
    r = 5.0                                   # continuously compounded
    par = par_yields_from_zero(lambda n: np.full_like(np.asarray(n, float), r), [2, 10])
    semi = 200 * (np.exp(r / 200) - 1)
    assert np.allclose(par, semi, atol=1e-8)


def test_fit_recovers_a_known_curve():
    true = [5.0, -2.0, 1.0, 2.0, 1.2, 9.0]
    m = np.array([1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    par = par_yields_from_zero(lambda n: svensson_yield(n, *true), m)
    p, fit = fit_svensson_par(m, par)
    assert np.abs(fit.to_numpy() - par).max() < 0.01        # within 1 bp of par yield
    z = svensson_yield([2, 5, 10], *p[:4], p[4], p[5])
    assert np.abs(z - svensson_yield([2, 5, 10], *true)).max() < 0.03


def test_zero_panel_matches_formula(gsw):
    z = zero_panel(gsw.iloc[:3], np.array([24, 120]))
    r = gsw.iloc[1]
    assert np.isclose(z.iloc[1, 1] * 100, svensson_yield(np.array([10.0]), r.BETA0, r.BETA1, r.BETA2, 0, r.TAU1, np.nan)[0])


def test_ns_factor_round_trip():
    import pandas as pd

    months = [3, 12, 24, 60, 120]
    f = np.array([[5.0, -2.0, 1.0]])
    Y = pd.DataFrame(ns_yields(f, months), columns=months)
    assert np.allclose(ns_factors(Y, months).to_numpy(), f)
