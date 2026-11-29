"""Score the out-of-sample forecasts: R-squared against the historical mean, Clark-West, Diebold-Mariano, Holm."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import clark_west, diebold_mariano, holm, r2_oos

BENCH = "hist_mean"


def periods(cfg) -> dict:
    hs = pd.Timestamp(cfg["study"]["holdout_start"])
    return {
        "full": (pd.Timestamp(cfg["study"]["oos_start"]), pd.Timestamp("2100-01-01")),
        "dev": (pd.Timestamp(cfg["study"]["oos_start"]), hs - pd.offsets.MonthEnd(1)),
        "holdout": (hs, pd.Timestamp("2100-01-01")),
        "1990s": (pd.Timestamp("1990-01-31"), pd.Timestamp("1999-12-31")),
        "2000s": (pd.Timestamp("2000-01-31"), pd.Timestamp("2008-11-30")),
        "zero_rates": (pd.Timestamp("2008-12-31"), pd.Timestamp("2015-11-30")),
        "2016_2021": (pd.Timestamp("2015-12-31"), pd.Timestamp("2021-12-31")),
        "hikes_2022": (pd.Timestamp("2022-01-31"), pd.Timestamp("2100-01-01")),
        "vintages": (pd.Timestamp("1999-08-31"), pd.Timestamp("2100-01-01")),
    }


PERIOD_LABELS = {"full": "1990 onward", "dev": "1990-2014", "holdout": "Holdout 2015+", "1990s": "1990s",
                 "2000s": "2000-2008", "zero_rates": "Zero rates 2009-2015", "2016_2021": "2016-2021",
                 "hikes_2022": "2022 onward", "vintages": "Real-time era 1999-08+", "recession": "Recessions", "expansion": "Expansions"}


def score(fc: pd.DataFrame, cfg, recession: pd.Series | None = None, lags: int = 12) -> pd.DataFrame:
    """One row per model x maturity x period. ``fc`` has date, model, maturity, forecast, actual."""
    wide = fc.pivot_table(index=["date", "maturity"], columns="model", values="forecast")
    act = fc.drop_duplicates(["date", "maturity"]).set_index(["date", "maturity"])["actual"]
    wide = wide.join(act).dropna(subset=["actual"])
    recs = []
    per = periods(cfg)
    masks = {k: (wide.index.get_level_values(0) >= a) & (wide.index.get_level_values(0) <= b)
             for k, (a, b) in per.items()}
    if recession is not None:
        r = recession.reindex(wide.index.get_level_values(0)).fillna(0).to_numpy() > 0
        masks["recession"], masks["expansion"] = r, ~r
    models = [c for c in wide.columns if c != "actual"]
    mats = sorted(wide.index.get_level_values(1).unique())
    for pname, mask in masks.items():
        sub = wide[mask]
        for n in mats + ["avg"]:
            s = sub if n == "avg" else sub.xs(n, level=1, drop_level=False)
            if n == "avg":
                s = s.groupby(level=0).mean()
            if len(s) < 24:
                continue
            a, b = s["actual"].to_numpy(), s[BENCH].to_numpy()
            for m in models:
                f = s[m].to_numpy()
                ok = np.isfinite(f)
                if ok.sum() < 24:
                    continue
                rec = {"period": pname, "maturity": n, "model": m, "n_obs": int(ok.sum()),
                       "r2_oos": r2_oos(a[ok], f[ok], b[ok]),
                       "rmse": float(np.sqrt(np.mean((a[ok] - f[ok]) ** 2))),
                       "hit_rate": float(np.mean(np.sign(f[ok] - b[ok]) == np.sign(a[ok] - b[ok]))),
                       "mean_fc": float(np.mean(f[ok]))}
                if m != BENCH:
                    rec["cw_t"], rec["cw_p"] = clark_west(a[ok], f[ok], b[ok], lags)
                    rec["dm_t"], rec["dm_p"] = diebold_mariano(a[ok], f[ok], b[ok], lags)
                recs.append(rec)
    out = pd.DataFrame(recs)
    out["cw_p_holm"] = np.nan
    for (_p, _n), g in out.groupby(["period", "maturity"]):
        idx = g.index[g.model != BENCH]
        out.loc[idx, "cw_p_holm"] = holm(out.loc[idx, "cw_p"].to_numpy())
    return out


def cumulative_sse(fc: pd.DataFrame, maturity) -> pd.DataFrame:
    """Goyal-Welch plot: cumulative (benchmark squared error - model squared error); rising = model winning."""
    s = fc[fc.maturity == maturity].pivot_table(index="date", columns="model", values="forecast")
    a = fc[fc.maturity == maturity].drop_duplicates("date").set_index("date")["actual"]
    s = s.loc[a.dropna().index]
    a = a.loc[s.index]
    e_b = (a - s[BENCH]) ** 2
    return pd.DataFrame({m: (e_b - (a - s[m]) ** 2).cumsum() for m in s.columns if m != BENCH})
