"""Changing anything after the forecast date must not change the forecast."""
import numpy as np
import pandas as pd

from ycbr.forecast import (
    _train_rows,
    f_acm,
    f_cp,
    f_cycle,
    f_diebold_li,
    f_fama_bliss,
    f_hist_mean,
    f_ln_macro,
    f_pca3,
)
from ycbr.panel import build_panel
from ycbr.strategy import butterfly

MODELS = [f_hist_mean, f_fama_bliss, f_cp, f_pca3, f_diebold_li, f_acm, f_cycle, f_ln_macro]


def _shocked(inputs, gsw, t):
    g2 = gsw.copy()
    after = g2.index > t
    g2.loc[after, "BETA0"] += 3.0
    g2.loc[after, "BETA2"] -= 2.0
    p2 = build_panel(g2)
    from dataclasses import replace

    tau2 = inputs.tau.copy()
    tau2[tau2.index > t] += 5
    mac2 = inputs.macro_final.copy()
    mac2[mac2.index > t] *= -3
    return replace(inputs, panel=p2, tau=tau2, macro_final=mac2)


def test_forecasts_ignore_the_future(inputs, gsw):
    t = inputs.panel.index[240]
    shocked = _shocked(inputs, gsw, t)
    for f in MODELS:
        a = f(inputs, t, _train_rows(inputs, t))
        b = f(shocked, t, _train_rows(shocked, t))
        assert np.allclose(a, b, atol=1e-10), f.__name__


def test_training_rows_mask_unrealised_targets(inputs):
    t = inputs.panel.index[200]
    rows = _train_rows(inputs, t)
    assert rows[-1] == inputs.panel.index[200 - 12]
    assert inputs.panel.rx.loc[rows].notna().all().all()


def test_butterfly_positions_ignore_the_future():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2000-01-03", periods=900)
    lvl = np.cumsum(rng.normal(0, 0.03, (900, 1)), 0) + 4
    y = pd.DataFrame(lvl + np.array([[-0.5, 0.0, 0.4]]) + rng.normal(0, 0.03, (900, 3)), index=idx, columns=[2, 5, 10])
    cfg = {"rv": {"window": 250, "entry_z": 1.5, "exit_z": 0.0, "max_days": 63, "cost_bps": 0.5}}
    a, _ = butterfly(y, cfg)
    y2 = y.copy()
    y2.iloc[600:] += 1.0
    b, _ = butterfly(y2, cfg)
    assert np.allclose(a.pos.iloc[:601], b.pos.iloc[:601])
