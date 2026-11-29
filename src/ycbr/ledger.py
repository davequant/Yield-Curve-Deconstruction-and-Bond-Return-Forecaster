"""A forward track record: each month's forecasts, written down before the outcome is known.

`ycbr ledger` re-estimates every model on all data to the latest complete month end and appends
its forecasts to reports/ledger.csv, unless that month is already there. Rows are never edited,
so the file is a dated, untouched out-of-sample record. A scheduled GitHub workflow runs it each
month and commits the file to main, so the deployed app picks it up on its next rebuild.
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

from . import data
from .config import Config
from .forecast import COMBO_MEMBERS, LABELS, _train_rows, make_models

log = logging.getLogger(__name__)


def latest_forecasts(cfg: Config, inp=None) -> pd.DataFrame:
    from .pipeline import build_inputs

    inp = inp or build_inputs(cfg, realtime=False)
    t = inp.panel.index[-1]
    rows = _train_rows(inp, t)
    out = []
    fc = {}
    for name, fn in make_models(cfg).items():
        try:
            fc[name] = np.asarray(fn(inp, t, rows), float)
        except Exception as e:  # pragma: no cover
            log.warning("%s failed: %s", name, e)
    fc["combo"] = np.nanmean(np.vstack([fc[m] for m in COMBO_MEMBERS if m in fc]), 0)
    g = data.gsw(cfg)
    asof = g.loc[:t].index[-1]
    for name, v in fc.items():
        for j, n in enumerate(inp.maturities):
            out.append({"forecast_date": t.date().isoformat(), "curve_as_of": asof.date().isoformat(),
                        "created": dt.date.today().isoformat(), "model": name, "maturity": n,
                        "forecast": round(float(v[j]), 6)})
    return pd.DataFrame(out)


def ledger_path(cfg: Config):
    return cfg.reports_dir / "ledger.csv"


def update_ledger(cfg: Config) -> pd.DataFrame:
    new = latest_forecasts(cfg)
    p = ledger_path(cfg)
    if p.exists():
        old = pd.read_csv(p)
        if (old.forecast_date == new.forecast_date.iloc[0]).any():
            log.info("ledger already has %s", new.forecast_date.iloc[0])
            return new.assign(label=new.model.map(LABELS))
        new_all = pd.concat([old, new], ignore_index=True)
    else:
        new_all = new
    new_all.to_csv(p, index=False)
    return new.assign(label=new.model.map(LABELS))


def score_ledger(led: pd.DataFrame, panel) -> pd.DataFrame:
    """Attach the realised annual excess return once 12 months have passed."""
    led = led.copy()
    led["forecast_date"] = pd.to_datetime(led.forecast_date)
    rx = panel.rx.stack().rename("actual").reset_index()
    rx.columns = ["forecast_date", "maturity", "actual"]
    return led.merge(rx, on=["forecast_date", "maturity"], how="left")
