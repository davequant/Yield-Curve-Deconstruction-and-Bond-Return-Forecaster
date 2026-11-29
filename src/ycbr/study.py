"""Turn saved forecasts into every table and series in reports/ (fast; no model fitting except replications)."""

from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from . import data
from .acm import fit_acm, term_premium
from .config import Config
from .curve import fit_svensson_par, svensson_yield
from .evaluate import BENCH, cumulative_sse, score
from .forecast import COMBO_MEMBERS, macro_design
from .panel import daily_zeros, month_end
from .pipeline import attach_actuals, build_inputs, monthly, save_realised
from .replication import diebold_li_rmse, in_sample, spanning_bootstrap
from .stats import deflated_sharpe, sharpe
from .strategy import butterfly, cost_sweep, etf_monthly, etf_study, timing_study

log = logging.getLogger(__name__)
CMT_YEARS = [1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]


def forecasts_path(cfg: Config):
    return cfg.reports_dir / "forecasts.csv.gz"


def load_forecasts(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(forecasts_path(cfg), parse_dates=["date"])


def merge_parts(cfg: Config) -> pd.DataFrame:
    parts = sorted(cfg.data_dir.glob("fc_part_*.csv.gz"))
    fc = pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in parts], ignore_index=True)
    fc = fc.drop_duplicates(["date", "model", "maturity"])
    from .pipeline import load_panel

    fc = fc[fc.date.isin(load_panel(cfg).index)]
    fc["forecast"] = fc.forecast.round(7)
    fc.to_csv(forecasts_path(cfg), index=False)
    return fc


def cmt_monthly(cfg: Config) -> pd.DataFrame:
    f = data.fred(cfg)[cfg["data"]["fred_cmt"]].dropna(how="all")
    m = f.groupby(f.index.to_period("M")).last()
    m.index = m.index.to_timestamp("M")
    return m


def own_curve(cfg: Config) -> pd.DataFrame:
    """Our Svensson fit to FRED's month-end constant-maturity par yields, against the Fed's GSW zeros."""
    m = cmt_monthly(cfg).loc["1977-01-31":]
    g = month_end(data.gsw(cfg))
    rows, x0 = [], None
    for d, r in m.iterrows():
        py = r.to_numpy(float)
        if np.isfinite(py).sum() < 6:
            continue
        p, fit = fit_svensson_par(np.array(CMT_YEARS), py, x0)
        x0 = p
        err = fit.to_numpy() - py[np.isfinite(py)]
        z = svensson_yield([2, 5, 10], *p[:4], p[4], p[5])
        rec = {"date": d, "rmse_bp": float(np.sqrt(np.mean(err ** 2)) * 100),
               "max_bp": float(np.abs(err).max() * 100), "n_points": int(np.isfinite(py).sum()),
               **{f"own{n}": float(v) for n, v in zip((2, 5, 10), z)}}
        if d in g.index:
            for n in (2, 5, 10):
                rec[f"gsw{n}"] = float(g.loc[d, f"SVENY{n:02d}"])
        rows.append(rec)
    return pd.DataFrame(rows).set_index("date")


def latest_curve(cfg: Config) -> dict:
    """Today's par curve from FRED H.15 with our Svensson fit, plus the latest GSW zero curve."""
    f = data.fred(cfg)[cfg["data"]["fred_cmt"]].dropna(how="all")
    last = f.dropna(thresh=8).iloc[-1]
    p, fit = fit_svensson_par(np.array(CMT_YEARS), last.to_numpy(float))
    grid = np.round(np.linspace(0.25, 30, 120), 3)
    g = data.gsw(cfg).iloc[-1]
    gz = svensson_yield(grid, g.BETA0, g.BETA1, g.BETA2, g.BETA3, g.TAU1, g.TAU2)
    gz = np.where(grid <= 30, gz, np.nan)
    month_ago = f.dropna(thresh=8).loc[:last.name - pd.Timedelta(days=28)].iloc[-1]
    year_ago = f.dropna(thresh=8).loc[:last.name - pd.Timedelta(days=365)].iloc[-1]
    return {"as_of": str(last.name.date()), "gsw_as_of": str(g.name.date()), "maturities": CMT_YEARS,
            "par": [None if not np.isfinite(v) else float(v) for v in last.to_numpy(float)],
            "par_month_ago": [None if not np.isfinite(v) else float(v) for v in month_ago.to_numpy(float)],
            "par_year_ago": [None if not np.isfinite(v) else float(v) for v in year_ago.to_numpy(float)],
            "params": [float(v) for v in p], "fit_rmse_bp": float(np.sqrt(np.mean((fit.to_numpy() - last.dropna().to_numpy()) ** 2)) * 100),
            "grid": grid.tolist(), "own_zero": svensson_yield(grid, *p[:4], p[4], p[5]).round(4).tolist(),
            "gsw_zero": np.round(gz, 4).tolist()}


def term_premia(cfg: Config, panel) -> pd.DataFrame:
    z = panel.zeros.loc[:, :120].dropna(subset=[120])
    z = z[z.index <= z.index[-1]]
    m = fit_acm(z, cfg["models"]["acm_k"])
    tp = term_premium(m, z, months=(24, 60, 120))
    acm = data.acm(cfg)[["ACMTP02", "ACMTP05", "ACMTP10", "ACMRNY10", "ACMY10"]]
    fr = data.fred(cfg)
    kw = monthly(fr["THREEFYTP10"]).rename("KWTP10")
    out = tp.join(acm, how="left").join(kw, how="left")
    out["y10"] = z[120] * 100
    return out


def run_reports(cfg: Config, n_boot: int = 2000) -> dict:
    rd = cfg.reports_dir
    inp = build_inputs(cfg, realtime=False)
    panel = inp.panel
    save_realised(cfg, panel)
    fc = attach_actuals(load_forecasts(cfg), panel)
    fr = data.fred(cfg)
    rec = monthly(fr["USREC"]) if "USREC" in fr else None

    log.info("scoring")
    sc = score(fc, cfg, rec, cfg["study"]["nw_lags"])
    sc.to_csv(rd / "scores.csv", index=False)

    main_models = ["eh", "hist_mean", "fama_bliss", "campbell_shiller", "cp", "pca3", "diebold_li", "acm",
                   "cycle", "ln_macro", "enet", "forest", "mlp", "combo"]
    cs = {}
    for n in list(cfg["study"]["maturities"]):
        c = cumulative_sse(fc[fc.model.isin(main_models)], n)
        cs[n] = c
    pd.concat(cs, names=["maturity"]).round(6).to_csv(rd / "cum_sse.csv.gz")

    log.info("strategies")
    tm, series = timing_study(fc, panel, cfg, main_models)
    sr_trials = tm[(tm.costs == "net") & (tm.period == "full") & (tm.model != BENCH)]
    trials = []
    for (m, _n), r in series.items():
        if m != BENCH:
            trials.append(r.net.mean() / r.net.std(ddof=1))
    dsr = []
    for (m, n), r in series.items():
        x = r.net.dropna()
        s = x.mean() / x.std(ddof=1)
        dsr.append({"model": m, "maturity": n, "dsr": deflated_sharpe(s, len(x), float(x.skew()),
                                                                       float(x.kurt() + 3), trials)})
    tm = tm.merge(pd.DataFrame(dsr), on=["model", "maturity"], how="left")
    tm.to_csv(rd / "timing.csv", index=False)
    del sr_trials
    pd.concat({f"{m}|{n}": r[["w", "gross", "net"]] for (m, n), r in series.items()}, names=["key", "date"]) \
        .round(6).to_csv(rd / "timing_returns.csv.gz")
    cost_sweep(series, cfg).to_csv(rd / "cost_sweep.csv", index=False)

    etf_ret = etf_monthly(data.etfs(cfg), monthly(fr["TB3MS"]).reindex(
        pd.date_range("2002-01-31", panel.index[-1], freq="ME")).ffill())
    et, eser = etf_study(fc, etf_ret, cfg, main_models)
    et.to_csv(rd / "etf.csv", index=False)
    pd.concat({f"{m}|{e}": r[["w", "net"]] for (m, e), r in eser.items()}, names=["key", "date"]) \
        .round(6).to_csv(rd / "etf_returns.csv.gz")

    log.info("butterfly")
    fly, fly_stats = butterfly(daily_zeros(data.gsw(cfg)), cfg)
    hs = pd.Timestamp(cfg["study"]["holdout_start"])
    h = fly.loc[hs:]
    fly_stats.update({"sharpe_net_holdout": sharpe(h.net_bp, 252), "bp_per_year_net_holdout": float(252 * h.net_bp.mean()),
                      "start": str(fly.dropna().index[0].date())})
    wk = fly[["net_bp", "gross_bp"]].resample("W-FRI").sum()
    wk["z"] = fly.z.resample("W-FRI").last()
    wk["pos"] = fly.pos.resample("W-FRI").last()
    wk.round(4).to_csv(rd / "butterfly_weekly.csv.gz")
    (rd / "butterfly.json").write_text(json.dumps(fly_stats, indent=1))

    log.info("replications")
    in_sample(panel, inp.tau, inp.macro_final).to_csv(rd / "in_sample.csv", index=False)
    dl = pd.concat([diebold_li_rmse(panel, "1985-01-31", "1994-01-31", "2000-12-31").assign(sample="1994-2000 (Diebold-Li)"),
                    diebold_li_rmse(panel, "1971-11-30", "1990-01-31", "2026-12-31").assign(sample="1990 onward")])
    dl.to_csv(rd / "diebold_li.csv", index=False)
    D = macro_design(inp.macro_final)
    pcs = panel.fwd.loc[:, list(range(1, 11))]
    from .stats import pca as _pca
    ok = pcs.dropna()
    S, _, _, _ = _pca(ok.to_numpy() * 100, 5)
    pc45 = pd.DataFrame(S[:, 3:5], index=ok.index, columns=["PC4", "PC5"])
    bs = []
    for name, extra in (("Cochrane-Piazzesi: forward PCs 4-5", pc45),
                        ("Ludvigson-Ng: macro F1, F1^3, F3, F4, F8", D[["F1", "F1^3", "F3", "F4", "F8"]]),
                        ("Ludvigson-Ng: all 8 macro factors", D[[f"F{i}" for i in range(1, 9)]]),
                        ("Cieslak-Povala: trend inflation", inp.tau.to_frame("tau"))):
        r = spanning_bootstrap(panel, extra, n_boot=n_boot, seed=cfg["models"]["seed"])
        r["test"] = name
        bs.append(r)
    pd.DataFrame(bs).to_csv(rd / "bootstrap.csv", index=False)

    log.info("curves and term premia")
    own_curve(cfg).round(4).to_csv(rd / "own_curve.csv")
    term_premia(cfg, panel).round(4).to_csv(rd / "term_premia.csv")

    # loadings and explained variance of the yield PCs (deconstruction view)
    Y = panel.yields_years(range(1, 11)).dropna() * 100
    S, L, mu, share = _pca(Y.to_numpy(), 3)
    pd.DataFrame(L, index=range(1, 11), columns=["level", "slope", "curvature"]).round(5).to_csv(rd / "pca_loadings.csv")
    pd.DataFrame(S, index=Y.index, columns=["level", "slope", "curvature"]).round(4).to_csv(rd / "pca_scores.csv")
    from .stats import pca as _p2
    _, _, _, share10 = _p2(Y.to_numpy(), 10)
    pd.Series(share10, index=range(1, 11), name="share").round(6).to_csv(rd / "pca_share.csv")

    (rd / "latest_curve.json").write_text(json.dumps(latest_curve(cfg)))
    meta = {"generated": str(dt.date.today()), "gsw_last": str(data.gsw(cfg).index[-1].date()),
            "oos_start": cfg["study"]["oos_start"], "holdout_start": cfg["study"]["holdout_start"],
            "last_realised": str(fc.dropna(subset=["actual"]).date.max().date()),
            "last_forecast": str(fc.date.max().date()), "combo_members": COMBO_MEMBERS,
            "n_vintages": len(list((cfg.data_dir / "fredmd_vintages").glob("*.csv")))}
    (rd / "meta.json").write_text(json.dumps(meta, indent=1))
    from .report import write_results_md
    write_results_md(cfg)
    return meta
