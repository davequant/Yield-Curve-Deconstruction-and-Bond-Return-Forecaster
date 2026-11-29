"""reports/RESULTS.md: every headline table as Markdown, rebuilt from the saved reports."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import Config
from .evaluate import PERIOD_LABELS
from .forecast import LABELS

LITERATURE = [
    ("Fama & Bliss (1987)", "The information in long-maturity forward rates", "American Economic Review 77(4)", "https://www.jstor.org/stable/1814541"),
    ("Campbell & Shiller (1991)", "Yield spreads and interest rate movements: a bird's eye view", "Review of Economic Studies 58(3)", "https://doi.org/10.2307/2298008"),
    ("Cochrane & Piazzesi (2005)", "Bond risk premia", "American Economic Review 95(1)", "https://doi.org/10.1257/0002828053828581"),
    ("Diebold & Li (2006)", "Forecasting the term structure of government bond yields", "Journal of Econometrics 130(2)", "https://doi.org/10.1016/j.jeconom.2005.03.005"),
    ("Gurkaynak, Sack & Wright (2007)", "The U.S. Treasury yield curve: 1961 to the present", "Journal of Monetary Economics 54(8)", "https://www.federalreserve.gov/data/nominal-yield-curve.htm"),
    ("Ludvigson & Ng (2009)", "Macro factors in bond risk premia", "Review of Financial Studies 22(12)", "https://doi.org/10.1093/rfs/hhp081"),
    ("Thornton & Valente (2012)", "Out-of-sample predictions of bond excess returns and forward rates", "Review of Financial Studies 25(10)", "https://doi.org/10.1093/rfs/hhs102"),
    ("Adrian, Crump & Moench (2013)", "Pricing the term structure with linear regressions", "Journal of Financial Economics 110(1)", "https://www.newyorkfed.org/research/data_indicators/term-premia-tabs"),
    ("Cieslak & Povala (2015)", "Expected returns in Treasury bonds", "Review of Financial Studies 28(10)", "https://doi.org/10.1093/rfs/hhv032"),
    ("McCracken & Ng (2016)", "FRED-MD: a monthly database for macroeconomic research", "Journal of Business & Economic Statistics 34(4)", "https://www.stlouisfed.org/research/economists/mccracken/fred-databases"),
    ("Bauer & Hamilton (2018)", "Robust bond risk premia", "Review of Financial Studies 31(2)", "https://doi.org/10.1093/rfs/hhx102"),
    ("Ghysels, Horan & Moench (2018)", "Forecasting through the rearview mirror: data revisions and bond return predictability", "Review of Financial Studies 31(2)", "https://www.newyorkfed.org/research/staff_reports/sr581.html"),
    ("Gargano, Pettenuzzo & Timmermann (2019)", "Bond return predictability: economic value and links to the macroeconomy", "Management Science 65(2)", "https://doi.org/10.1287/mnsc.2017.2829"),
    ("Bianchi, Buchner & Tamoni (2021)", "Bond risk premiums with machine learning", "Review of Financial Studies 34(2)", "https://doi.org/10.1093/rfs/hhaa062"),
    ("Clark & West (2007)", "Approximately normal tests for equal predictive accuracy in nested models", "Journal of Econometrics 138(1)", "https://doi.org/10.1016/j.jeconom.2006.05.023"),
    ("Campbell & Thompson (2008)", "Predicting excess stock returns out of sample", "Review of Financial Studies 21(4)", "https://doi.org/10.1093/rfs/hhm055"),
    ("Bailey & Lopez de Prado (2014)", "The deflated Sharpe ratio", "Journal of Portfolio Management 40(5)", "https://doi.org/10.3905/jpm.2014.40.5.094"),
]


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and not np.isfinite(v)) else str(v) for v in r) + " |")
    return "\n".join(out)


def r2_table(sc: pd.DataFrame, period: str) -> pd.DataFrame:
    t = sc[sc.period == period].pivot_table(index="model", columns="maturity", values="r2_oos")
    p = sc[sc.period == period].pivot_table(index="model", columns="maturity", values="cw_p_holm")
    order = [m for m in LABELS if m in t.index]
    rows = []
    for m in order:
        row = {"Model": LABELS[m]}
        for n in sorted(t.columns, key=lambda c: (c == "avg", int(c) if c != "avg" else 0)):
            v, q = t.loc[m, n], p.loc[m, n] if m in p.index and n in p.columns else np.nan
            star = "**" if np.isfinite(q) and q < 0.05 and v > 0 else ""
            row[f"{n}y" if n != "avg" else "Average"] = f"{star}{100 * v:.1f}{star}"
        rows.append(row)
    return pd.DataFrame(rows)


def write_results_md(cfg: Config) -> str:
    rd = cfg.reports_dir
    meta = json.loads((rd / "meta.json").read_text())
    sc = pd.read_csv(rd / "scores.csv")
    sc["maturity"] = sc.maturity.astype(str)
    parts = [f"# Results\n\nGenerated {meta['generated']} from the Fed GSW curve to {meta['gsw_last']}. "
             f"Out-of-sample forecasts from {meta['oos_start'][:7]}, realised returns to {meta['last_realised'][:7]}. "
             "Holdout from 2015.\n"]
    for per in ("full", "dev", "holdout"):
        parts.append(f"## Out-of-sample R² vs the historical mean, {PERIOD_LABELS[per]} (%)\n\n"
                     "Bold: positive and Clark-West p < 0.05 after Holm adjustment across models.\n\n" + _md(r2_table(sc, per)))
    tm = pd.read_csv(rd / "timing.csv")
    t = tm[(tm.costs == "net") & (tm.period == "full")].copy()
    t["Model"] = t.model.map(LABELS)
    tt = t.pivot_table(index="Model", columns="maturity", values="cer_gain") * 100
    tt.columns = [f"{c}y" for c in tt.columns]
    parts.append("## Duration timing: certainty-equivalent gain over the historical mean after costs (% a year)\n\n"
                 + _md(tt.round(2).reset_index()))
    tt = t.pivot_table(index="Model", columns="maturity", values="sharpe")
    tt.columns = [f"{c}y" for c in tt.columns]
    parts.append("## Duration timing: net Sharpe ratio\n\n" + _md(tt.round(2).reset_index()))
    et = pd.read_csv(rd / "etf.csv")
    e = et[et.period == "full"].copy()
    e["Model"] = e.model.map(LABELS)
    parts.append("## Treasury ETFs: net Sharpe ratio\n\n" + _md(e.pivot_table(index="Model", columns="etf", values="sharpe").round(2).reset_index()))
    parts.append("## Treasury ETFs: certainty-equivalent gain over the historical mean (% a year)\n\n"
                 + _md((e.pivot_table(index="Model", columns="etf", values="cer_gain") * 100).round(2).reset_index()))
    ins = pd.read_csv(rd / "in_sample.csv")
    parts.append("## In-sample replications (GSW curve)\n\n" + _md(ins[["paper", "sample", "spec", "r2", "published_r2"]].round(3)))
    bs = pd.read_csv(rd / "bootstrap.csv")
    parts.append("## Bauer-Hamilton spanning bootstrap\n\n" + _md(bs[["test", "r2_pcs", "r2_with_extra", "gain", "boot_p95", "p_value"]].round(3)))
    dl = pd.read_csv(rd / "diebold_li.csv")
    parts.append("## Diebold-Li yield forecasts: RMSE ratio to the random walk (below 1 = better)\n\n"
                 + _md(dl.pivot_table(index=["sample", "horizon"], columns="maturity_m", values="ratio").round(3).reset_index()))
    fly = json.loads((rd / "butterfly.json").read_text())
    parts.append("## 2s5s10s butterfly\n\n" + _md(pd.DataFrame([fly]).round(3)))
    parts.append("## References\n\n" + "\n".join(f"- {a}. *{t}*. {j}. {u}" for a, t, j, u in LITERATURE))
    text = "\n\n".join(parts) + "\n"
    (rd / "RESULTS.md").write_text(text)
    return text
