"""Streamlit dashboard: interactive views over the saved study and the live Treasury curve."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ycbr import data
from ycbr.config import load_config
from ycbr.curve import gsw_max_years, ns_factors, svensson_forward, svensson_yield, zero_panel
from ycbr.evaluate import PERIOD_LABELS
from ycbr.forecast import LABELS
from ycbr.pipeline import page_panel
from ycbr.webpage import MAIN

cfg = load_config()
TEMPLATE = "plotly_dark"
PAL = ["#b48cff", "#ff7eb6", "#5ec8e5", "#f2c14e", "#7fd18b", "#ff9f6e", "#8f9aa3", "#e58fff", "#6ea2ff",
       "#3cc3c9", "#d6d66b", "#f07070", "#a0e0b0", "#c0a0ff"]
COLORS = {m: PAL[i % len(PAL)] for i, m in enumerate(MAIN)}
COLORS["hist_mean"] = "#93a3ad"
MATS = cfg["study"]["maturities"]
HOLDOUT = pd.Timestamp(cfg["study"]["holdout_start"])


def fig_layout(fig: go.Figure, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(template=TEMPLATE, height=height, margin=dict(l=50, r=20, t=30, b=40),
                      legend=dict(orientation="h", y=-0.15), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", **kw)
    return fig


def holdout_line(fig: go.Figure) -> None:
    fig.add_vline(x=HOLDOUT, line_dash="dash", line_color="#93a3ad")
    fig.add_annotation(x=HOLDOUT, y=1, yref="paper", text="holdout", showarrow=False, xanchor="left")


@st.cache_data
def report(name: str, **kw):
    p = cfg.reports_dir / name
    if not p.exists():
        return None
    return json.loads(p.read_text()) if name.endswith(".json") else pd.read_csv(p, **kw)


@st.cache_data(ttl=6 * 3600, show_spinner="Loading the Fed GSW curve...")
def gsw() -> pd.DataFrame:
    try:
        return data.gsw(cfg)
    except Exception as e:  # network or source failure
        st.error(f"The Fed GSW curve could not be downloaded: {e}")
        return pd.DataFrame()


@st.cache_data(show_spinner="Building the return panel...")
def panel_frames():
    p = page_panel(cfg)
    return p.rx, p.yields_years([1, 2, 5, 10])


PAGES = ["Curve explorer", "Term premium", "Forecast race", "Duration timing", "Treasury ETFs",
         "Butterfly", "Published results", "Forward ledger"]
page = st.sidebar.radio("Page", PAGES)
st.sidebar.caption("Backtests are research on historical data and do not guarantee future performance. "
                   "Nothing here is investment advice.")

sc = report("scores.csv")
if sc is None:
    st.error("No saved study found. Run `make all` first.")
    st.stop()
sc["maturity"] = sc.maturity.astype(str)

# ----------------------------------------------------------------------------- curve explorer
if page == "Curve explorer":
    st.title("Curve explorer")
    st.write("The Federal Reserve's fitted Treasury zero curve (Gurkaynak, Sack and Wright), any day since 1961. "
             "Pick two dates to compare the curve's level, slope and shape.")
    g = gsw()
    if g.empty:
        st.stop()
    me = g.groupby(g.index.to_period("M")).tail(1)
    dates = list(me.index.date)
    c = st.columns(2)
    d1 = c[0].select_slider("Date", dates, value=dates[-1], format_func=lambda d: d.strftime("%Y-%m-%d"))
    d2 = c[1].select_slider("Compare with", dates, value=dates[max(0, len(dates) - 13)],
                            format_func=lambda d: d.strftime("%Y-%m-%d"))
    kind = st.radio("Show", ["Zero yields", "Instantaneous forwards"], horizontal=True)
    n = np.linspace(0.25, 30, 120)
    fig = go.Figure()
    for d, col, dash in ((d1, "#b48cff", "solid"), (d2, "#ff7eb6", "dot")):
        r = me.loc[pd.Timestamp(d)]
        prm = [r.BETA0, r.BETA1, r.BETA2, r.BETA3, r.TAU1, r.TAU2]
        y = (svensson_yield if kind == "Zero yields" else svensson_forward)(n, *prm)
        top = max(k for k in range(1, 31) if np.isfinite(r.get(f"SVENY{k:02d}", np.nan))) if any(
            np.isfinite(r.get(f"SVENY{k:02d}", np.nan)) for k in range(1, 31)) else 30
        m = n <= top
        fig.add_scatter(x=n[m], y=y[m], name=str(d), line=dict(color=col, dash=dash, width=3))
    st.plotly_chart(fig_layout(fig, 440, xaxis_title="Maturity (years)", yaxis_title="Percent"), width="stretch")
    st.caption("The curve is drawn only out to the longest bond the Fed used that day.")
    st.subheader("Level, slope and curvature through time")
    st.write("Nelson-Siegel factors (Diebold-Li loadings, λ = 0.0609) fitted each month to the 3-month to 10-year zeros.")
    months = [3, 6, 12, 24, 36, 60, 84, 120]
    Z = zero_panel(me, months, gsw_max_years(me)) * 100
    f = ns_factors(Z.dropna(), months, cfg["models"]["dl_lambda"])
    fig = go.Figure()
    for col, nm, cl in zip(f.columns, ["Level", "Slope", "Curvature"], ["#b48cff", "#ff7eb6", "#5ec8e5"]):
        fig.add_scatter(x=f.index, y=f[col], name=nm, line=dict(color=cl))
    st.plotly_chart(fig_layout(fig, 380, yaxis_title="Percent"), width="stretch")

# ----------------------------------------------------------------------------- term premium
elif page == "Term premium":
    st.title("Term premium")
    st.write("A long yield is the average short rate expected over the bond's life plus a term premium. Our own "
             "ACM affine model (five principal components, three-step regressions) splits the GSW curve that way. "
             "The New York Fed's published ACM and the Kim-Wright estimate are shown for comparison.")
    tp = report("term_premia.csv", index_col=0, parse_dates=True)
    mat = st.radio("Maturity", ["10", "5", "2"], horizontal=True, format_func=lambda m: f"{m}-year")
    fig = go.Figure()
    fig.add_scatter(x=tp.index, y=tp[f"fit{mat}"], name="Yield (our fit)", line=dict(color="#e8e8f0"))
    fig.add_scatter(x=tp.index, y=tp[f"rn{mat}"], name="Expected short rates", line=dict(color="#5ec8e5"))
    fig.add_scatter(x=tp.index, y=tp[f"tp{mat}"], name="Term premium (ours)", line=dict(color="#b48cff", width=3))
    acm = f"ACMTP{int(mat):02d}"
    if acm in tp:
        fig.add_scatter(x=tp.index, y=tp[acm], name="Term premium (NY Fed ACM)", line=dict(color="#ff7eb6", dash="dot"))
    if mat == "10" and "KWTP10" in tp:
        fig.add_scatter(x=tp.index, y=tp.KWTP10, name="Term premium (Kim-Wright)", line=dict(color="#f2c14e", dash="dash"))
    fig.add_hline(y=0, line_color="#93a3ad")
    st.plotly_chart(fig_layout(fig, 480, yaxis_title="Percent"), width="stretch")
    if acm in tp:
        both = tp[[f"tp{mat}", acm]].dropna()
        k = st.columns(3)
        k[0].metric("Latest term premium (ours)", f"{tp[f'tp{mat}'].dropna().iloc[-1]:.2f}%")
        k[1].metric("Correlation with NY Fed ACM", f"{both.corr().iloc[0, 1]:.3f}")
        k[2].metric("Mean gap", f"{100 * (both.iloc[:, 0] - both.iloc[:, 1]).mean():+.0f} bp")

# ----------------------------------------------------------------------------- forecast race
elif page == "Forecast race":
    st.title("Forecast race")
    st.write("Each model forecasts the next 12 months' excess return on Treasury zeros, every month since 1990, "
             "using only data available at the time. R² is measured against the historical-mean forecast "
             "(Campbell-Thompson); above zero beats it.")
    c = st.columns(2)
    per = c[0].selectbox("Period", [k for k in PERIOD_LABELS if k in set(sc.period)], format_func=PERIOD_LABELS.get)
    mat = c[1].selectbox("Maturity", [str(m) for m in MATS] + ["avg"],
                         index=len(MATS), format_func=lambda m: "Average" if m == "avg" else f"{m}-year")
    q = sc[(sc.period == per) & (sc.maturity == mat) & sc.model.isin(LABELS) & (sc.model != "hist_mean")].copy()
    q = q.sort_values("r2_oos")
    q["sig"] = (q.cw_p_holm < 0.05) & (q.r2_oos > 0)
    fig = go.Figure(go.Bar(x=100 * q.r2_oos, y=q.model.map(LABELS), orientation="h",
                           marker_color=np.where(q.sig, "#7fd18b", np.where(q.r2_oos > 0, "#b48cff", "#f07070")),
                           customdata=np.c_[q.cw_p_holm, q.n_obs],
                           hovertemplate="%{y}: %{x:.1f}%<br>Holm CW p = %{customdata[0]:.3f}, n = %{customdata[1]}<extra></extra>"))
    fig.add_vline(x=0, line_color="#93a3ad")
    st.plotly_chart(fig_layout(fig, 520, xaxis_title="Out-of-sample R² (%)", xaxis_range=[max(-60, 100 * q.r2_oos.min() - 3),
                    max(5, 100 * q.r2_oos.max() + 3)]), width="stretch")
    st.caption("Green: positive and significant (Clark-West, Holm-adjusted p < 0.05). Violet: positive, not significant.")
    if mat != "avg":
        fc = report("forecasts.csv.gz", parse_dates=["date"])
        rx, _ = panel_frames()
        picks = st.multiselect("Forecast against realised return", [m for m in MAIN if m in set(fc.model)],
                               default=["hist_mean", "campbell_shiller", "mlp"], format_func=LABELS.get)
        w = fc[fc.maturity == int(mat)].pivot_table(index="date", columns="model", values="forecast")
        fig = go.Figure()
        fig.add_scatter(x=w.index, y=100 * rx[int(mat)].reindex(w.index), name="Realised", line=dict(color="#e8e8f0", width=1))
        for m in picks:
            fig.add_scatter(x=w.index, y=100 * w[m], name=LABELS[m], line=dict(color=COLORS.get(m)))
        holdout_line(fig)
        st.plotly_chart(fig_layout(fig, 420, yaxis_title="12-month excess return (%)"), width="stretch")
        cs = report("cum_sse.csv.gz", parse_dates=["date"])
        g = cs[cs.maturity == int(mat)].set_index("date")
        fig = go.Figure()
        for m in picks:
            if m in g:
                fig.add_scatter(x=g.index, y=g[m], name=LABELS[m], line=dict(color=COLORS.get(m)))
        fig.add_hline(y=0, line_color="#93a3ad")
        holdout_line(fig)
        st.subheader("Cumulative squared-error gain over the historical mean")
        st.caption("Goyal-Welch plot: rising means the model is beating the historical mean over that stretch.")
        st.plotly_chart(fig_layout(fig, 380), width="stretch")
    show = q.sort_values("r2_oos", ascending=False)[["model", "n_obs", "r2_oos", "rmse", "hit_rate", "cw_t", "cw_p",
                                                     "cw_p_holm", "dm_p"]].copy()
    show["model"] = show.model.map(LABELS)
    st.dataframe(show.rename(columns={"model": "Model", "n_obs": "Months", "r2_oos": "R² OOS", "rmse": "RMSE",
                                      "hit_rate": "Hit rate", "cw_t": "CW t", "cw_p": "CW p", "cw_p_holm": "CW p (Holm)",
                                      "dm_p": "DM p"}).style.format(
        {"R² OOS": "{:.1%}", "RMSE": "{:.4f}", "Hit rate": "{:.0%}", "CW t": "{:.2f}", "CW p": "{:.3f}",
         "CW p (Holm)": "{:.3f}", "DM p": "{:.3f}"}), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- duration timing
elif page == "Duration timing":
    st.title("Duration timing")
    s = cfg["strategy"]
    st.write(f"Each month a mean-variance investor (risk aversion {s['gamma']}) holds a weight between "
             f"{s['w_min']} and {s['w_max']} in one Treasury zero, set by the model's forecast and the last "
             f"{s['var_window']} months of variance. Costs are charged on every change in the weight.")
    tr = report("timing_returns.csv.gz", parse_dates=["date"])
    keys = set(tr.key)
    c = st.columns([1.4, 1, 1.6])
    models = [m for m in MAIN if f"{m}|10" in keys and m not in ("eh", "hist_mean")]
    model = c[0].selectbox("Model", models, index=models.index("cycle") if "cycle" in models else 0, format_func=LABELS.get)
    mat = c[1].selectbox("Maturity", MATS, index=len(MATS) - 1, format_func=lambda m: f"{m}-year")
    base = float(s["cost_bps"].get(str(mat), 1.0))
    cost = c[2].slider("Cost per unit traded (bp)", 0.0, 20.0, base, 0.5)

    def series(m):
        g = tr[tr.key == f"{m}|{mat}"].set_index("date")
        turn = g.w.diff().abs().fillna(g.w.abs())
        return g.assign(net=g.gross - turn * cost * 1e-4, turn=turn)

    r, h = series(model), series("hist_mean")
    gam = s["gamma"]

    def stats(x):
        return 12 * x.mean(), x.mean() / x.std() * np.sqrt(12), 12 * (x.mean() - 0.5 * gam * x.var())

    a, b = stats(r.net), stats(h.net)
    k = st.columns(4)
    k[0].metric("Return / yr (net)", f"{100 * a[0]:.2f}%", f"{100 * (a[0] - b[0]):+.2f}% vs hist. mean")
    k[1].metric("Sharpe (net)", f"{a[1]:.2f}", f"{a[1] - b[1]:+.2f}")
    k[2].metric("CER gain / yr", f"{100 * (a[2] - b[2]):+.2f}%")
    k[3].metric("Turnover / yr", f"{12 * r.turn.mean():.1f}x")
    fig = go.Figure()
    fig.add_scatter(x=r.index, y=np.exp(r.gross.cumsum()), name=f"{LABELS[model]}, before costs",
                    line=dict(color=COLORS.get(model), dash="dot"))
    fig.add_scatter(x=r.index, y=np.exp(r.net.cumsum()), name=f"{LABELS[model]}, after costs",
                    line=dict(color=COLORS.get(model), width=3))
    fig.add_scatter(x=h.index, y=np.exp(h.net.cumsum()), name="Historical mean, after costs", line=dict(color="#93a3ad"))
    holdout_line(fig)
    st.plotly_chart(fig_layout(fig, 440, yaxis_type="log", yaxis_title="Value of $1 (excess of bills)"), width="stretch")
    fig = go.Figure()
    fig.add_scatter(x=r.index, y=r.w, name=LABELS[model], line=dict(color=COLORS.get(model)))
    fig.add_scatter(x=h.index, y=h.w, name="Historical mean", line=dict(color="#93a3ad"))
    st.subheader("Weight in the zero")
    st.plotly_chart(fig_layout(fig, 300), width="stretch")
    tm = report("timing.csv")
    t = tm[(tm.model == model) & (tm.maturity == mat) & (tm.costs == "net")]
    if len(t):
        st.caption("Saved results at the base cost, by period. DSR is the deflated Sharpe ratio across every "
                   "model and maturity tried; 0.95 or more would be convincing.")
        st.dataframe(t[["period", "ann_return", "sharpe", "cer_gain", "max_dd", "buy_hold_sharpe", "dsr"]].assign(
            period=t.period.map(PERIOD_LABELS)).style.format(
            {"ann_return": "{:.2%}", "sharpe": "{:.2f}", "cer_gain": "{:+.2%}", "max_dd": "{:.1%}",
             "buy_hold_sharpe": "{:.2f}", "dsr": "{:.2f}"}, na_rep="–"), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- ETFs
elif page == "Treasury ETFs":
    st.title("Treasury ETFs")
    st.write("The same forecasts used to time real Treasury ETFs (SHY, IEF and TLT from 2005, IEI and TLH from 2010), with 2 bp "
             "per unit traded. Each ETF is matched to the nearest forecast maturity and scaled by its duration.")
    er = report("etf_returns.csv.gz", parse_dates=["date"])
    et = report("etf.csv")
    etfs = list(dict.fromkeys(k.split("|")[1] for k in er.key))
    etf = st.radio("ETF", etfs, horizontal=True, index=etfs.index("TLT") if "TLT" in etfs else 0)
    models = [m for m in MAIN if f"{m}|{etf}" in set(er.key) and m != "eh"]
    picks = st.multiselect("Models", models, default=[m for m in ("hist_mean", "campbell_shiller", "mlp", "combo")
                                                      if m in models], format_func=LABELS.get)
    fig = go.Figure()
    for m in picks:
        g = er[er.key == f"{m}|{etf}"].set_index("date")
        fig.add_scatter(x=g.index, y=(1 + g.net).cumprod(), name=LABELS[m], line=dict(color=COLORS.get(m)))
    holdout_line(fig)
    st.plotly_chart(fig_layout(fig, 440, yaxis_title="Value of $1 (excess of bills)"), width="stretch")
    t = et[(et.etf == etf) & (et.period == "full") & et.model.isin(models)].sort_values("sharpe", ascending=False)
    st.dataframe(t[["model", "ann_return", "ann_vol", "sharpe", "cer_gain", "max_dd", "buy_hold_sharpe"]].assign(
        model=t.model.map(LABELS)).style.format({"ann_return": "{:.2%}", "ann_vol": "{:.2%}", "sharpe": "{:.2f}",
                                                 "cer_gain": "{:+.2%}", "max_dd": "{:.1%}", "buy_hold_sharpe": "{:.2f}"},
                                                na_rep="–"), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- butterfly
elif page == "Butterfly":
    st.title("2s5s10s butterfly")
    rv = cfg["rv"]
    st.write(f"A relative-value trade: the 5-year yield against a hedge of the 2- and 10-year, fitted on the last "
             f"{rv['window']} days. Enter when the residual's z-score passes {rv['entry_z']}, exit at "
             f"{rv['exit_z']} or after {rv['max_days']} days, trading the next day at {rv['cost_bps']} bp per leg per side.")
    fly = report("butterfly_weekly.csv.gz", parse_dates=["date"]).set_index("date")
    stt = report("butterfly.json") or {}
    k = st.columns(4)
    for i, (key, lab, fmt) in enumerate([("sharpe_net", "Net Sharpe", "{:.2f}"), ("sharpe_net_holdout", "Holdout Sharpe", "{:.2f}"),
                                         ("bp_per_year_net", "bp a year, net", "{:.1f}"), ("trades", "Trades", "{:.0f}")]):
        if key in stt and stt[key] is not None:
            k[i].metric(lab, fmt.format(stt[key]))
    fig = go.Figure()
    fig.add_scatter(x=fly.index, y=fly.gross_bp.cumsum(), name="Before costs", line=dict(color="#93a3ad", dash="dot"))
    fig.add_scatter(x=fly.index, y=fly.net_bp.cumsum(), name="After costs", line=dict(color="#b48cff", width=3))
    holdout_line(fig)
    st.plotly_chart(fig_layout(fig, 420, yaxis_title="Cumulative P&L (bp of yield)"), width="stretch")
    st.caption("Most of the after-cost profit came in 1979-1982, when curve dislocations were huge. Since then "
               "the trade has roughly paid its costs and no more, and it has lost money since 2015.")
    fig = go.Figure(go.Scatter(x=fly.index, y=fly.z, line=dict(color="#5ec8e5", width=1), name="z-score"))
    for lvl in (rv["entry_z"], -rv["entry_z"]):
        fig.add_hline(y=lvl, line_dash="dot", line_color="#ff7eb6")
    st.subheader("Signal")
    st.plotly_chart(fig_layout(fig, 300), width="stretch")
    with st.expander("All statistics"):
        st.json(stt)

# ----------------------------------------------------------------------------- published results
elif page == "Published results":
    st.title("Published results")
    st.write("Before trusting the out-of-sample race, the code has to reproduce what the papers found in sample, "
             "on their own sample periods.")
    ins = report("in_sample.csv")
    st.subheader("In-sample regressions on the Fed GSW curve")
    st.dataframe(ins, hide_index=True, width="stretch")
    st.caption("The papers used the Fama-Bliss CRSP discount bonds; GSW is a smoothed fit, which damps the "
               "tent-shaped Cochrane-Piazzesi factor, so its R² comes out lower.")
    st.subheader("Bauer-Hamilton spanning bootstrap")
    st.write("Does a predictor add to the first three principal components of yields, once small-sample bias is "
             "allowed for? p is the share of 2,000 bootstrap samples, generated with no extra predictability, "
             "that show a larger R² gain.")
    st.dataframe(report("bootstrap.csv"), hide_index=True, width="stretch")
    st.subheader("Diebold-Li yield forecasts against the random walk")
    dl = report("diebold_li.csv")
    st.dataframe(dl.pivot_table(index=["sample", "horizon"], columns="maturity_m", values="ratio").round(3),
                 width="stretch")
    st.caption("RMSE ratio to the no-change forecast; below 1 means Diebold-Li wins.")
    oc = report("own_curve.csv", index_col=0, parse_dates=True)
    if oc is not None:
        st.subheader("Our own curve fit against the Fed's")
        fig = go.Figure(go.Scatter(x=oc.index, y=oc.rmse_bp, line=dict(color="#b48cff"), name="Fit error"))
        for m in (2, 5, 10):
            fig.add_scatter(x=oc.index, y=100 * (oc[f"own{m}"] - oc[f"gsw{m}"]), name=f"Gap to GSW, {m}y",
                            line=dict(width=1))
        st.plotly_chart(fig_layout(fig, 360, yaxis_title="Basis points"), width="stretch")
        st.caption("Svensson fitted to FRED constant-maturity par yields each month: the pricing error and the gap "
                   "between our zero yields and the Fed's.")

# ----------------------------------------------------------------------------- ledger
elif page == "Forward ledger":
    st.title("Forward ledger")
    st.write("Every month a GitHub workflow appends each model's forecast for the next 12 months to an "
             "append-only file in the repository. Once a year has passed, the realised return is filled in. "
             "Nothing in this table can be revised after the fact.")
    led = report("ledger.csv", parse_dates=["forecast_date"])
    if led is None or led.empty:
        st.info("The ledger has no entries yet.")
        st.stop()
    from ycbr.ledger import score_ledger
    from ycbr.pipeline import page_panel as _pp

    sl = score_ledger(led, _pp(cfg))
    d = st.selectbox("Forecast made on", sorted(sl.forecast_date.dt.date.unique(), reverse=True))
    q = sl[sl.forecast_date.dt.date == d]
    piv = q.pivot_table(index="model", columns="maturity", values="forecast") * 100
    piv.index = piv.index.map(lambda m: LABELS.get(m, m))
    piv.columns = [f"{c}y" for c in piv.columns]
    st.dataframe(piv.style.format("{:+.2f}%"), width="stretch", height=36 * (len(piv) + 1) + 4)
    st.caption("Forecast of the 12-month return over bills, in percent.")
    if "actual" in sl and sl.actual.notna().any():
        done = sl.dropna(subset=["actual"])
        st.subheader("Scored so far")
        st.dataframe(done, hide_index=True, width="stretch")
