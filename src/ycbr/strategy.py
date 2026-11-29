"""Economic value: do the forecasts make money after costs?

1. Duration timing (Thornton & Valente 2012; Gargano, Pettenuzzo & Timmermann 2019).
   Each month a mean-variance investor with risk aversion gamma holds
   w = clip(E[rx] / (gamma * var), w_min, w_max) in an n-year zero and the rest
   in the 1-month bill. E[rx] is the model's annual forecast divided by 12; the
   variance is the trailing 60-month variance of monthly excess returns. Gains
   are measured as the certainty-equivalent return (CER) over an investor who
   uses the historical mean, after a cost on every unit of notional traded.

2. The same rule on Treasury ETFs (SHY, IEI, IEF, TLH, TLT), using the forecast
   for the closest zero maturity scaled by the ETF's duration.

3. Curve relative value: a 2s5s10s butterfly hedged against level and slope,
   traded daily on its z-score, one day after the signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import sharpe

ETF_MAP = {"SHY": (2, 1.9), "IEI": (5, 4.4), "IEF": (7, 7.2), "TLH": (10, 11.5), "TLT": (10, 16.5)}


def mv_weights(mu: pd.Series, var: pd.Series, gamma: float, lo: float, hi: float) -> pd.Series:
    return (mu / (gamma * var)).clip(lo, hi)


def run_timing(mu_month: pd.Series, ret: pd.Series, var: pd.Series, gamma: float, lo: float, hi: float,
               cost_bps: float) -> pd.DataFrame:
    """Monthly portfolio. mu_month, var known at t; ret is the excess return from t to t+1 (stored at t)."""
    df = pd.DataFrame({"mu": mu_month, "ret": ret, "var": var}).dropna()
    w = mv_weights(df.mu, df["var"], gamma, lo, hi)
    turn = w.diff().abs().fillna(w.abs())
    gross = w * df.ret
    net = gross - turn * cost_bps * 1e-4
    return pd.DataFrame({"w": w, "gross": gross, "net": net, "turnover": turn})


def cer(x: pd.Series, gamma: float) -> float:
    """Annualised certainty-equivalent return of monthly excess returns (simple approximation)."""
    x = x.dropna()
    return float(12 * (x.mean() - 0.5 * gamma * x.var(ddof=1)))


def summarize(r: pd.DataFrame, gamma: float, col: str = "net") -> dict:
    x = r[col]
    curve = np.exp(x.cumsum())
    return {"ann_return": float(12 * x.mean()), "ann_vol": float(np.sqrt(12) * x.std(ddof=1)),
            "sharpe": sharpe(x), "cer": cer(x, gamma), "max_dd": float((curve / curve.cummax() - 1).min()),
            "turnover": float(12 * r.turnover.mean()), "avg_w": float(r.w.mean()), "n": int(len(x))}


def timing_study(fc: pd.DataFrame, panel, cfg, models: list[str]) -> tuple[pd.DataFrame, dict]:
    """All models x maturities on constant-maturity zeros. Returns (summary table, monthly returns)."""
    s = cfg["strategy"]
    g, lo, hi = s["gamma"], s["w_min"], s["w_max"]
    win = s["var_window"]
    rows, series = [], {}
    for n in sorted(fc.maturity.unique()):
        ret = panel.rx1m[n]
        var = ret.shift(1).rolling(win).var()          # only returns that have realised by t
        cost = float(s["cost_bps"].get(str(n), s["cost_bps"].get(n, 1.0)))
        for m in models:
            f = fc[(fc.model == m) & (fc.maturity == n)].set_index("date")["forecast"]
            if f.dropna().empty:
                continue
            r = run_timing(f / 12, ret, var, g, lo, hi, cost)
            series[(m, n)] = r
    bench = {n: series[("hist_mean", n)] for n in sorted(fc.maturity.unique()) if ("hist_mean", n) in series}
    hs = pd.Timestamp(cfg["study"]["holdout_start"])
    for (m, n), r in series.items():
        for pname, sl in (("full", slice(None)), ("dev", slice(None, hs - pd.Timedelta(days=1))),
                          ("holdout", slice(hs, None))):
            rr, bb = r.loc[sl], bench[n].loc[sl]
            if len(rr) < 24:
                continue
            for col in ("gross", "net"):
                d = summarize(rr, g, col)
                d.update({"model": m, "maturity": n, "period": pname, "costs": col,
                          "cer_gain": d["cer"] - cer(bb[col], g),
                          "buy_hold_sharpe": sharpe(panel.rx1m[n].reindex(rr.index))})
                rows.append(d)
    return pd.DataFrame(rows), series


def cost_sweep(series: dict, cfg) -> pd.DataFrame:
    g = cfg["strategy"]["gamma"]
    rows = []
    for (m, n), r in series.items():
        for c in cfg["strategy"]["cost_sweep"]:
            net = r.gross - r.turnover * c * 1e-4
            rows.append({"model": m, "maturity": n, "cost_bps": c, "sharpe": sharpe(net), "cer": cer(net, g)})
    out = pd.DataFrame(rows)
    b = out[out.model == "hist_mean"].set_index(["maturity", "cost_bps"])["cer"]
    out["cer_gain"] = out.cer - b.reindex(pd.MultiIndex.from_arrays([out.maturity, out.cost_bps])).to_numpy()
    return out


# ----------------------------------------------------------------------------- ETFs

def etf_monthly(px: pd.DataFrame, bill: pd.Series) -> pd.DataFrame:
    """Monthly log excess returns of each ETF over the 3-month bill, stored at the start of the month."""
    m = px.groupby(px.index.to_period("M")).last()
    m.index = m.index.to_timestamp("M")
    r = np.log(m).diff().shift(-1)
    b = bill.reindex(r.index).ffill() / 1200
    return r.sub(b, axis=0)


def etf_study(fc: pd.DataFrame, etf_ret: pd.DataFrame, cfg, models: list[str]) -> tuple[pd.DataFrame, dict]:
    s = cfg["strategy"]
    g, lo, hi, cost = s["gamma"], s["w_min"], s["w_max"], s["etf_cost_bps"]
    rows, series = [], {}
    for etf, (n, dur) in ETF_MAP.items():
        if etf not in etf_ret:
            continue
        ret = etf_ret[etf]
        var = ret.shift(1).rolling(36).var()
        for m in models:
            f = fc[(fc.model == m) & (fc.maturity == n)].set_index("date")["forecast"]
            r = run_timing(f / 12 * dur / n, ret, var, g, lo, hi, cost)
            if len(r) < 24:
                continue
            series[(m, etf)] = r
    hs = pd.Timestamp(cfg["study"]["holdout_start"])
    for (m, etf), r in series.items():
        b = series[("hist_mean", etf)]
        for pname, sl in (("full", slice(None)), ("dev", slice(None, hs - pd.Timedelta(days=1))),
                          ("holdout", slice(hs, None))):
            rr, bb = r.loc[sl], b.loc[sl]
            if len(rr) < 24:
                continue
            d = summarize(rr, g, "net")
            d.update({"model": m, "etf": etf, "period": pname, "cer_gain": d["cer"] - cer(bb.net, g),
                      "buy_hold_sharpe": sharpe(etf_ret[etf].reindex(rr.index)),
                      "start": str(rr.index[0].date())})
            rows.append(d)
    return pd.DataFrame(rows), series


# ----------------------------------------------------------------------------- butterfly

def butterfly(y: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    """PCA-style hedged 2s5s10s fly: residual of y5 on (y2, y10) over a rolling window, traded on its z-score.

    The signal at day t uses data up to t; the position earns the change in the fly from t+1 to t+2.
    P&L is in basis points of yield on a body DV01 of one; costs are charged per unit DV01 traded on all legs.
    """
    c = cfg["rv"]
    W, ez, xz, md, cb = c["window"], c["entry_z"], c["exit_z"], c["max_days"], c["cost_bps"]
    Y = y[[2, 5, 10]].dropna().to_numpy() * 100          # percent -> bp
    T = len(Y)
    pos = np.zeros(T)
    hb = np.full((T, 2), np.nan)
    z = np.full(T, np.nan)
    held, side = 0, 0.0
    for t in range(W, T):
        X = np.column_stack([np.ones(W), Y[t - W + 1:t + 1, [0, 2]]])
        b = np.linalg.lstsq(X, Y[t - W + 1:t + 1, 1], rcond=None)[0]
        res = Y[t - W + 1:t + 1, 1] - X @ b
        z[t] = (res[-1] - res.mean()) / res.std(ddof=1)
        hb[t] = b[1:]
        if side != 0:
            held += 1
            if (side > 0 and z[t] <= xz) or (side < 0 and z[t] >= -xz) or held >= md:
                side, held = 0.0, 0
        if side == 0:
            if z[t] > ez:
                side, held = 1.0, 0       # body yield too high: receive the body (long 5y), pay the wings
            elif z[t] < -ez:
                side, held = -1.0, 0
        pos[t] = side
    idx = y[[2, 5, 10]].dropna().index
    dY = np.vstack([np.zeros((1, 3)), np.diff(Y, axis=0)])
    # position decided at t is put on at the t+1 close and earns the move from t+1 to t+2
    p = pd.Series(pos, idx).shift(1).fillna(0)
    h = pd.DataFrame(hb, idx).shift(1).ffill().fillna(0)
    fly_chg = dY[:, 1] - h[0].to_numpy() * dY[:, 0] - h[1].to_numpy() * dY[:, 2]
    gross = -p.shift(1).fillna(0) * fly_chg                 # receive body: gain when the body yield falls
    legs = 1 + h[0].abs() + h[1].abs()
    cost = p.diff().abs().fillna(0) * legs * cb
    out = pd.DataFrame({"z": z, "pos": p, "gross_bp": gross, "net_bp": gross - cost}, index=idx)
    trades = int((p.diff().abs() > 0).sum() // 2)
    stats = {"sharpe_gross": sharpe(out.gross_bp, 252), "sharpe_net": sharpe(out.net_bp, 252),
             "bp_per_year_net": float(252 * out.net_bp.mean()), "bp_per_year_gross": float(252 * out.gross_bp.mean()),
             "trades": trades, "time_in_market": float((p != 0).mean())}
    return out, stats
