"""Build the results page: one self-contained HTML file with every number inlined.

The same page is the Streamlit app's home view and the static page from `make web`,
so both always show the same results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .evaluate import PERIOD_LABELS
from .forecast import COMBO_MEMBERS, GROUPS, LABELS
from .report import LITERATURE

PLACEHOLDER = "__YCBR_DATA__"
MAIN = ["eh", "hist_mean", "fama_bliss", "campbell_shiller", "cp", "pca3", "diebold_li", "acm", "cycle",
        "ln_macro", "enet", "forest", "mlp", "combo"]


def _r(x, d=5):
    a = np.round(np.asarray(x, dtype=float), d)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel()]


def _records(df: pd.DataFrame, d: int = 5) -> list[dict]:
    return json.loads(df.round(d).to_json(orient="records"))


def _dates(idx) -> list[str]:
    return [pd.Timestamp(d).strftime("%Y-%m") for d in idx]


def build_page_data(cfg: Config) -> dict:
    rd = cfg.reports_dir
    meta = json.loads((rd / "meta.json").read_text())
    D: dict = {"meta": {**meta, "labels": LABELS, "groups": GROUPS, "main": MAIN, "combo": COMBO_MEMBERS,
                        "maturities": cfg["study"]["maturities"], "periods": PERIOD_LABELS,
                        "strategy": {k: v for k, v in cfg["strategy"].items() if k != "cost_bps"},
                        "cost_bps": cfg["strategy"]["cost_bps"], "rv": cfg["rv"]}}
    sc = pd.read_csv(rd / "scores.csv")
    # only offer the periods that were actually scored, so no view comes up empty
    D["meta"]["periods"] = {k: v for k, v in PERIOD_LABELS.items() if k in set(sc.period)}
    keep = ["period", "maturity", "model", "n_obs", "r2_oos", "rmse", "cw_t", "cw_p", "cw_p_holm", "dm_p", "hit_rate"]
    D["scores"] = _records(sc[keep], 5)

    fc = pd.read_csv(rd / "forecasts.csv.gz", parse_dates=["date"])
    from .pipeline import attach_actuals, page_panel

    panel = page_panel(cfg)
    fa = attach_actuals(fc[fc.model.isin(MAIN)], panel)
    series = {}
    for n in cfg["study"]["maturities"]:
        w = fa[fa.maturity == n].pivot_table(index="date", columns="model", values="forecast")
        a = fa[fa.maturity == n].drop_duplicates("date").set_index("date")["actual"].reindex(w.index)
        series[str(n)] = {"dates": _dates(w.index), "actual": _r(a, 5), **{m: _r(w[m], 5) for m in w.columns}}
    D["forecasts"] = series
    cs = pd.read_csv(rd / "cum_sse.csv.gz", parse_dates=["date"])
    D["cum_sse"] = {str(n): {"dates": _dates(g.date), **{m: _r(g[m], 5) for m in g.columns if m not in ("maturity", "date")}}
                    for n, g in cs.groupby("maturity")}

    tm = pd.read_csv(rd / "timing.csv")
    D["timing"] = _records(tm, 5)
    tr = pd.read_csv(rd / "timing_returns.csv.gz", parse_dates=["date"])
    D["timing_returns"] = {}
    for key, g in tr.groupby("key"):
        m, n = key.split("|")
        if m in MAIN:
            g = g.set_index("date")
            D["timing_returns"][key] = {"dates": _dates(g.index), "gross": _r(g.gross, 6), "w": _r(g.w, 4)}
    D["cost_sweep"] = _records(pd.read_csv(rd / "cost_sweep.csv"), 5)
    D["etf"] = _records(pd.read_csv(rd / "etf.csv"), 5)
    er = pd.read_csv(rd / "etf_returns.csv.gz", parse_dates=["date"])
    D["etf_returns"] = {k: {"dates": _dates(g.date), "net": _r(g.net, 6)} for k, g in er.groupby("key")}

    fly = pd.read_csv(rd / "butterfly_weekly.csv.gz", parse_dates=["date"]).set_index("date")
    D["fly"] = {"dates": [d.strftime("%Y-%m-%d") for d in fly.index], "net": _r(fly.net_bp.cumsum(), 2),
                "gross": _r(fly.gross_bp.cumsum(), 2), "z": _r(fly.z, 2), "pos": _r(fly.pos, 0),
                "stats": json.loads((rd / "butterfly.json").read_text())}

    D["in_sample"] = _records(pd.read_csv(rd / "in_sample.csv"), 4)
    D["bootstrap"] = _records(pd.read_csv(rd / "bootstrap.csv"), 4)
    D["diebold_li"] = _records(pd.read_csv(rd / "diebold_li.csv"), 4)

    tp = pd.read_csv(rd / "term_premia.csv", index_col=0, parse_dates=True)
    D["term_premia"] = {"dates": _dates(tp.index), **{c: _r(tp[c], 3) for c in tp.columns}}
    oc = pd.read_csv(rd / "own_curve.csv", index_col=0, parse_dates=True)
    D["own_curve"] = {"dates": _dates(oc.index), **{c: _r(oc[c], 3) for c in oc.columns}}
    L = pd.read_csv(rd / "pca_loadings.csv", index_col=0)
    S = pd.read_csv(rd / "pca_scores.csv", index_col=0, parse_dates=True)
    share = pd.read_csv(rd / "pca_share.csv", index_col=0)["share"]
    D["pca"] = {"maturities": L.index.tolist(), **{f"load_{c}": _r(L[c], 4) for c in L.columns},
                "share": _r(share, 5), "dates": _dates(S.index), **{c: _r(S[c], 3) for c in S.columns}}
    y = panel.yields_years([1, 2, 5, 10]) * 100
    D["yields"] = {"dates": _dates(y.index), **{str(c): _r(y[c], 3) for c in y.columns}}

    from .live import load_latest_curve

    D["curve"] = load_latest_curve(cfg)
    last = fc.date.max()
    lf = fc[(fc.date == last) & fc.model.isin(MAIN)]
    D["latest"] = {"date": last.strftime("%Y-%m-%d"),
                   "rows": _records(lf.pivot_table(index="model", columns="maturity", values="forecast").reset_index(), 5)}
    lp = rd / "ledger.csv"
    if lp.exists():
        from .ledger import score_ledger

        led = score_ledger(pd.read_csv(lp), panel)
        led["forecast_date"] = led.forecast_date.dt.strftime("%Y-%m-%d")
        D["ledger"] = _records(led, 5)
    D["literature"] = [{"authors": a, "title": t, "journal": j, "url": u} for a, t, j, u in LITERATURE]
    D["verdicts"] = verdicts(cfg, sc, tm, pd.read_csv(rd / "etf.csv"), D)
    return D


def _r2(sc, model, mat, period="full"):
    q = sc[(sc.model == model) & (sc.maturity.astype(str) == str(mat)) & (sc.period == period)]
    return float(q.r2_oos.iloc[0]) if len(q) else float("nan")


def _p(sc, model, mat, period="full"):
    q = sc[(sc.model == model) & (sc.maturity.astype(str) == str(mat)) & (sc.period == period)]
    return float(q.cw_p_holm.iloc[0]) if len(q) else float("nan")


def verdicts(cfg, sc, tm, et, D) -> list[dict]:
    """Headline findings, written from the numbers so the text can never drift from the tables."""
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    out = []
    # 1. best model on average
    avg = sc[(sc.period == "full") & (sc.maturity.astype(str) == "avg") & sc.model.isin(MAIN) & (sc.model != "hist_mean")]
    best = avg.sort_values("r2_oos", ascending=False).iloc[0]
    hold = _r2(sc, best.model, "avg", "holdout")
    out.append({"tone": "good" if best.r2_oos > 0 and best.cw_p_holm < 0.05 else "warn",
                "title": "What beats the historical mean",
                "text": f"{LABELS[best.model]} has the best out-of-sample R² averaged across maturities: {pct(best.r2_oos)} "
                        f"from 1990 (Holm-adjusted Clark-West p {'< 0.001' if best.cw_p_holm < 0.001 else f'= {best.cw_p_holm:.3f}'}) and {pct(hold)} in the 2015+ holdout. "
                        f"The forecast combination: {pct(_r2(sc, 'combo', 'avg'))} and {pct(_r2(sc, 'combo', 'avg', 'holdout'))}."})
    out.append({"tone": "bad", "title": "The famous factors fail out of sample",
                "text": f"Cochrane-Piazzesi scores {pct(_r2(sc, 'cp', 'avg'))}, Ludvigson-Ng macro {pct(_r2(sc, 'ln_macro', 'avg'))} "
                        f"and Diebold-Li {pct(_r2(sc, 'diebold_li', 'avg'))} against the historical mean since 1990, "
                        "matching Thornton-Valente and the public replications. In-sample they still look strong."})
    rt, rv = _r2(sc, "ln_macro", "avg", "vintages"), _r2(sc, "ln_macro_revised", "avg", "vintages")
    et_, ev = _r2(sc, "enet", "avg", "vintages"), _r2(sc, "enet_revised", "avg", "vintages")
    flat = [n for n, a, b in (("Ludvigson-Ng", rt, rv), ("the elastic net", et_, ev)) if b > a]
    title = ("Revised data flatter the macro models" if len(flat) == 2 else
             f"Revised data flatter {flat[0]}" if flat else "Revised data do not help the macro models")
    out.append({"tone": "warn", "title": title,
                "text": f"Since 1999-08, with the macro data as first published: Ludvigson-Ng {pct(rt)}, elastic net {pct(et_)}. "
                        f"With today's revised data: {pct(rv)} and {pct(ev)}. "
                        + ("Both models lose to the historical mean either way; revised data move "
                           + (", ".join(flat) if flat else "neither") + " closer, so studies on revised data can overstate "
                           "what an investor could have known." if rv < 0 and ev < 0 and rt < 0 and et_ < 0 else
                           "Studies that use revised data can overstate what an investor could have known.")})
    t = tm[(tm.costs == "net") & (tm.period == "full") & tm.model.isin(MAIN) & (tm.model != "hist_mean")]
    b = t.sort_values("cer_gain", ascending=False).iloc[0]
    th = tm[(tm.costs == "net") & (tm.period == "holdout") & (tm.model == b.model) & (tm.maturity == b.maturity)]
    out.append({"tone": "good" if b.cer_gain > 0.005 and b.dsr > 0.95 else "warn", "title": "Money after costs",
                "text": f"The best duration-timing rule is {LABELS[b.model]} on the {int(b.maturity)}-year zero: "
                        f"{100 * b.cer_gain:+.2f}% a year of certainty-equivalent return over the historical-mean investor "
                        f"after costs, net Sharpe {b.sharpe:.2f} (buy and hold {b.buy_hold_sharpe:.2f}), deflated Sharpe "
                        f"{b.dsr:.2f}" + (f", holdout gain {100 * th.cer_gain.iloc[0]:+.2f}% a year." if len(th) else ".")
                        + (f" Its R² on that maturity is {pct(_r2(sc, b.model, int(b.maturity)))}: the sign of the forecast is "
                           "useful even where the size is not." if _r2(sc, b.model, int(b.maturity)) < 0 else "")
                        + (" No rule passes the deflated-Sharpe bar of 0.95." if t.dsr.max() < 0.95 else "")})
    return out


def render_page(cfg: Config, template: Path, data: dict | None = None, live: bool = True) -> str:
    html = Path(template).read_text(encoding="utf-8")
    payload = json.dumps(data or build_page_data(cfg), separators=(",", ":")).replace("</", "<\\/")
    return html.replace(PLACEHOLDER, payload)
