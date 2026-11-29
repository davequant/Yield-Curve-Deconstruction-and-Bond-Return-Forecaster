"""End-to-end study: data -> panel -> out-of-sample forecasts -> evaluation -> strategies -> reports."""

from __future__ import annotations

import logging
import pickle

import numpy as np
import pandas as pd

from . import data
from .config import Config
from .forecast import Inputs, make_models, make_revised_models, run_oos
from .macro import factors_from, realtime_factors, trend_inflation
from .panel import Panel, build_panel

log = logging.getLogger(__name__)


def monthly(s: pd.Series) -> pd.Series:
    s = s.dropna()
    out = s.groupby(s.index.to_period("M")).last()
    out.index = out.index.to_timestamp("M")
    return out


def load_panel(cfg: Config) -> Panel:
    return build_panel(data.gsw(cfg), max_n=10, horizon=cfg["study"]["horizon"])


class SavedPanel:
    """The slice of the panel the results page needs, read from reports/realised.csv.gz.

    Used when the GSW file cannot be downloaded (offline CI, a blocked network), so the page still builds.
    """

    def __init__(self, df: pd.DataFrame):
        self.rx = df[[c for c in df.columns if c.startswith("rx")]].rename(columns=lambda c: int(c[2:]))
        self.zeros = df[[c for c in df.columns if c.startswith("y")]].rename(columns=lambda c: int(c[1:]))
        self.index = df.index

    def yields_years(self, years) -> pd.DataFrame:
        return self.zeros[[12 * int(n) for n in years]].set_axis(list(years), axis=1)


def save_realised(cfg: Config, panel: Panel) -> None:
    rx = panel.rx.add_prefix("rx")
    y = panel.zeros[[12, 24, 60, 120]].add_prefix("y")
    pd.concat([rx, y], axis=1).round(7).to_csv(cfg.reports_dir / "realised.csv.gz")


def page_panel(cfg: Config):
    """The full panel when the GSW data can be had, else the saved slice."""
    try:
        return load_panel(cfg)
    except Exception as e:  # offline: fall back to the committed slice
        log.warning("GSW curve unavailable (%s); using reports/realised.csv.gz", e)
        return SavedPanel(pd.read_csv(cfg.reports_dir / "realised.csv.gz", index_col=0, parse_dates=True))


def build_inputs(cfg: Config, panel: Panel | None = None, realtime: bool = True) -> Inputs:
    st, md = cfg["study"], cfg["models"]
    panel = panel or load_panel(cfg)
    fr = data.fred(cfg)
    lag = st["macro_lag"]
    tau = trend_inflation(monthly(fr["CPILFESL"]), md["cycle_v"], md["cycle_window"])
    tau = tau.shift(lag, freq="ME").reindex(panel.index).ffill()
    lv, tc = data.fredmd_current(cfg)
    final = factors_from(lv, tc, md["ln_factors"])
    final.index = final.index + pd.offsets.MonthEnd(lag)
    final = final.reindex(final.index.union(panel.index)).ffill().reindex(panel.index)
    rt = realtime_macro(cfg, panel.index) if realtime else {}
    return Inputs(panel=panel, tau=tau, macro_final=final, macro_rt=rt, macro_lag=lag,
                  maturities=tuple(st["maturities"]), horizon=st["horizon"], start=pd.Timestamp(st["sample_start"]))


def realtime_macro(cfg: Config, dates: pd.DatetimeIndex) -> dict:
    cache = cfg.data_dir / "macro_realtime.pkl"
    k = cfg["models"]["ln_factors"]
    if cache.exists():
        with open(cache, "rb") as f:
            got = pickle.load(f)
        if got.get("k") == k and set(got["keys"]) >= {d for d in dates if got["avail"].get(d)}:
            return got["factors"]
    vint = data.fredmd_vintages(cfg)
    log.info("estimating macro factors in each of %d FRED-MD vintages", len(vint))
    fac = realtime_factors(cfg, vint, dates, k, None, data.load_vintage)
    with open(cache, "wb") as f:
        pickle.dump({"k": k, "keys": list(fac), "avail": {d: v is not None for d, v in fac.items()},
                     "factors": fac}, f)
    return fac


def oos_dates(cfg: Config, panel: Panel) -> pd.DatetimeIndex:
    idx = panel.index
    return idx[idx >= pd.Timestamp(cfg["study"]["oos_start"])]


def run_forecasts(cfg: Config, inp: Inputs, models: list[str] | None = None) -> pd.DataFrame:
    ms = make_models(cfg)
    if models:
        ms = {k: v for k, v in ms.items() if k in models}
    fc = run_oos(inp, ms, oos_dates(cfg, inp.panel))
    return fc


def attach_actuals(fc: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    rx = panel.rx.stack().rename("actual").reset_index()
    rx.columns = ["date", "maturity", "actual"]
    return fc.merge(rx, on=["date", "maturity"], how="left")


def run_all_forecasts(cfg: Config, inp: Inputs, seeds: list[int] | None = None) -> pd.DataFrame:
    """The main race, the revised-data macro runs, and the neural network under other seeds."""
    from .forecast import _ML

    dates = oos_dates(cfg, inp.panel)
    log.info("main race: %d models x %d months", len(make_models(cfg)), len(dates))
    main = run_oos(inp, make_models(cfg), dates)
    log.info("revised-data macro runs")
    rev = run_oos(inp, make_revised_models(cfg), dates)
    rev = rev[rev.model != "hist_mean"]
    parts = [main, rev]
    for sd in seeds or []:
        log.info("neural network, seed %d", sd)
        r = run_oos(inp, {"hist_mean": make_models(cfg)["hist_mean"],
                          f"mlp_seed{sd}": _ML("mlp", sd, cfg["study"]["refit_ml"])}, dates, progress=False)
        parts.append(r[r.model != "hist_mean"])
    return pd.concat(parts, ignore_index=True)


__all__ = ["load_panel", "build_inputs", "run_forecasts", "run_all_forecasts", "attach_actuals", "monthly", "np"]
