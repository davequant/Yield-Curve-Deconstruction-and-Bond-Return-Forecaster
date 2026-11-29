"""Generate notebooks/research_walkthrough.ipynb (run it with `make notebook`)."""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# CurveCast: yield curve deconstruction and bond return forecasts

This notebook walks through the study step by step. Every calculation calls the `ycbr`
package, so the notebook holds no logic of its own and can't drift from the pipeline.

1. Data: the Fed's fitted Treasury curve, FRED and the NY Fed term premium.
2. Deconstructing the curve: Svensson, Nelson-Siegel, principal components.
3. The term premium from our own ACM affine model.
4. Excess returns and the classic predictors, in sample.
5. The out-of-sample race: 14 models against the historical mean.
6. Real-time against revised macro data.
7. Does it make money? Duration timing, Treasury ETFs and a butterfly, after costs.
8. Conclusions.

Run `make all` first so the data in `data/` and the saved results in `reports/` exist.
""")
code("""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ycbr import data
from ycbr.acm import fit_acm, term_premium
from ycbr.config import load_config
from ycbr.curve import ns_factors, svensson_yield
from ycbr.evaluate import PERIOD_LABELS
from ycbr.forecast import LABELS
from ycbr.pipeline import load_panel
from ycbr.stats import pca

plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True, "grid.alpha": 0.3})
cfg = load_config()
R = cfg.reports_dir
""")
md("## 1. Data")
code("""
gsw = data.gsw(cfg)
panel = load_panel(cfg)
print(f"GSW daily curve parameters: {gsw.index[0].date()} to {gsw.index[-1].date()} ({len(gsw):,} days)")
print(f"Monthly panel: {panel.index[0].date()} to {panel.index[-1].date()}, zero yields at 1 to {panel.zeros.columns.max()} months")
panel.yields_years([1, 2, 5, 10]).mul(100).plot(title="Zero-coupon Treasury yields (%)");
""")
md("""
- **Fed GSW curve** (Gurkaynak, Sack and Wright 2007): the Federal Reserve's daily Svensson fit to
  off-the-run Treasuries since 1961. We rebuild zero yields at every monthly maturity from the six
  published parameters, and never beyond the longest bond the Fed used that day.
- **Returns**: log prices are $p^{(n)} = -n\\,y^{(n)}$. The one-year excess return on an $n$-year
  zero is $rx^{(n)}_{t+1} = p^{(n-1)}_{t+1} - p^{(n)}_t - y^{(1)}_t$, stored at the forecast date $t$.
- **FRED**: constant-maturity par yields (for our own curve fit and today's curve), core CPI for the
  Cieslak-Povala trend inflation, the recession indicator and bill rates.
- **FRED-MD**: 128 monthly macro series, current and every monthly vintage since 1999-08.
""")
md("## 2. Deconstructing the curve")
code("""
day = gsw.index[-1]
r = gsw.loc[day]
n = np.linspace(0.25, 30, 120)
y = svensson_yield(n, r.BETA0, r.BETA1, r.BETA2, r.BETA3, r.TAU1, r.TAU2)
plt.plot(n, y)
plt.title(f"Svensson zero curve on {day.date()}")
plt.xlabel("years")
plt.ylabel("%");
""")
code("""
Z = panel.zeros.loc[:, [12 * k for k in range(1, 11)]].dropna() * 100
S, L, mu, share = pca(Z.to_numpy(), 10)
print("share of variance explained by the first three:", np.round(share[:3], 5))
pd.DataFrame(L[:, :3], index=range(1, 11), columns=["level", "slope", "curvature"]).plot(
    marker="o", title="Principal component loadings by maturity (years)");
""")
md("""
Level explains about 98.6% of the variance in yield levels and the first three components all but
0.004%. The Fed's curve is smooth by construction, so this overstates how simple raw bond prices are.
Small components still matter for returns: Cochrane-Piazzesi's tent factor lives partly in the fourth
and fifth components.
""")
code("""
months = [3, 6, 12, 24, 36, 60, 84, 120]
f = ns_factors(panel.zeros[months].dropna() * 100, months, cfg["models"]["dl_lambda"])
f.plot(title="Nelson-Siegel level, slope and curvature (Diebold-Li loadings)");
""")
md("## 3. The term premium")
code("""
z = panel.zeros.loc[:, :120].dropna(subset=[120])
model = fit_acm(z, cfg["models"]["acm_k"])
tp = term_premium(model, z)
acm = data.acm(cfg)
both = tp[["tp10"]].rename(columns={"tp10": "ours"}).join(acm["ACMTP10"].rename("NY Fed ACM")).dropna()
both.plot(title="10-year term premium (%)")
print(f"correlation {both.corr().iloc[0, 1]:.3f}, mean gap {100 * (both.ours - both['NY Fed ACM']).mean():+.0f} bp")
""")
md("""
Our three-step regression estimate (Adrian, Crump and Moench 2013) on the GSW curve tracks the New
York Fed's published series closely. The term premium was high in the early 1980s, drifted down for
four decades, turned negative in the 2010s and has come back since 2022.
""")
md("## 4. Excess returns and the classic predictors, in sample")
code("""
pd.read_csv(R / "in_sample.csv").round(3)
""")
md("""
On the papers' own samples the classic regressions come close to what was published. Our numbers are
a little lower for Cochrane-Piazzesi because the smoothed GSW curve damps its tent-shaped factor
(the paper used Fama-Bliss CRSP discount bonds).

The Bauer-Hamilton (2018) bootstrap asks whether a predictor adds to the first three principal
components once small-sample bias is allowed for. In sample, every extra predictor passes:
""")
code("""
pd.read_csv(R / "bootstrap.csv")[["test", "r2_pcs", "r2_with_extra", "gain", "boot_p95", "p_value"]].round(3)
""")
md("## 5. The out-of-sample race")
md("""
Each month from 1990, each model is estimated on data up to that month only (with the last 12
months of targets masked, since their returns are not yet known) and forecasts the next year's
excess return at 2, 3, 5, 7 and 10 years. R² is against the historical-mean forecast
(Campbell-Thompson 2008). Significance uses Clark-West (2007) with Newey-West(12) errors and a Holm
adjustment across models.
""")
code("""
sc = pd.read_csv(R / "scores.csv")
sc["maturity"] = sc.maturity.astype(str)
t = sc[(sc.maturity == "avg") & sc.period.isin(["full", "dev", "holdout"])].pivot_table(
    index="model", columns="period", values="r2_oos")[["full", "dev", "holdout"]]
t.index = t.index.map(lambda m: LABELS.get(m, m.replace("mlp_seed", "Neural network, seed ")))
(100 * t).round(1).sort_values("full", ascending=False).rename(columns=PERIOD_LABELS)
""")
md("""
- The **neural network** (an ensemble of five small networks on forwards, PCs and macro factors) and
  the **forecast combination** beat the historical mean by about 10% of the variance, significantly,
  and hold up in the 2015+ holdout.
- The plain **Campbell-Shiller and Fama-Bliss** spread regressions come next, around 8-9%.
- The famous multi-factor models lose: **Cochrane-Piazzesi, Diebold-Li, PCA and Ludvigson-Ng** all
  have large negative R² against the historical mean, as Thornton and Valente (2012) found.
- The four extra **neural-network seeds** (same model, different random starts) score between about
  10% and 15%, so the headline network is not a lucky draw; if anything it is one of the weaker seeds.
- The **expectations hypothesis** (zero premium) does very well in the holdout only because bond
  returns after 2015 were negative.
""")
code("""
cs = pd.read_csv(R / "cum_sse.csv.gz", parse_dates=["date"])
g = cs[cs.maturity == 10].set_index("date")
g[["campbell_shiller", "cp", "mlp", "combo"]].rename(columns=LABELS).plot(
    title="Cumulative squared-error gain over the historical mean, 10-year (rising = winning)");
""")
md("## 6. Real-time against revised macro data")
code("""
v = sc[(sc.period == "vintages") & (sc.maturity == "avg") & sc.model.isin(
    ["ln_macro", "ln_macro_revised", "enet", "enet_revised"])][["model", "r2_oos", "n_obs"]]
v.assign(model=v.model.map(LABELS), r2_oos=(100 * v.r2_oos).round(1))
""")
md("""
From 1999-08 each forecast can use the FRED-MD vintage that was actually published that month,
lagged one month. With today's revised data the elastic net looks much better (about −10% instead
of −33%); Ludvigson-Ng is poor either way. Ghysels, Horan and Moench (2018) make the same point:
revised data overstate what was knowable.

One change was made after the first full run and is disclosed here: Ludvigson-Ng's cubed first
factor produced forecasts of −300% in April and May 2020, so each month the macro regressors are
clipped to the range seen in the training window.
""")
md("## 7. Does it make money?")
code("""
tm = pd.read_csv(R / "timing.csv")
q = tm[(tm.costs == "net") & (tm.period == "full") & (tm.maturity == 10)].copy()
q["model"] = q.model.map(LABELS)
q.set_index("model")[["ann_return", "sharpe", "cer_gain", "max_dd", "buy_hold_sharpe", "dsr"]].round(3).sort_values(
    "cer_gain", ascending=False)
""")
md("""
A mean-variance investor (risk aversion 5, weights between −1 and 2, 60-month variance) times the
10-year zero with each forecast, paying 2 bp per unit traded. The certainty-equivalent gain is over
the same investor using the historical mean. The best rules add 3-4% a year, but none reaches a
deflated Sharpe ratio (Bailey and López de Prado 2014) of 0.95 once every model and maturity tried is
counted. The cycle factor has a negative R² at 10 years yet the largest gain: its sign is right more
often than its size.
""")
code("""
tr = pd.read_csv(R / "timing_returns.csv.gz", parse_dates=["date"])
for m in ["hist_mean", "cycle", "mlp", "campbell_shiller"]:
    s = tr[tr.key == f"{m}|10"].set_index("date").net
    plt.plot(np.exp(s.cumsum()), label=LABELS[m])
plt.yscale("log")
plt.legend()
plt.title("Timing the 10-year zero after costs (value of $1 over bills)");
""")
code("""
et = pd.read_csv(R / "etf.csv")
e = et[et.period == "full"].pivot_table(index="model", columns="etf", values="sharpe")
e.index = e.index.map(LABELS)
e.round(2)
""")
md("""
On real Treasury ETFs (from 2005, IEI and TLH from 2010; 2 bp per unit traded) the neural network
times every fund with a net Sharpe ratio of roughly 0.6-0.9, against 0.04-0.2 for buying and holding. That is the strongest
practical result in the study, over a single 20-year sample dominated by falling then rising rates.
""")
code("""
print(json.dumps(json.loads((R / "butterfly.json").read_text()), indent=1))
""")
md("""
The PCA-hedged 2s5s10s butterfly earns about 8 bp of yield a year before costs, about 2 bp after, and
loses in the holdout. Mean reversion in curve shape is real but too small to pay for trading it at
these costs.
""")
md("""
## 8. Conclusions

- The Fed's curve is almost entirely level, slope and curvature, and our own ACM model reproduces
  the New York Fed's term premium.
- In sample the textbook predictors look strong and pass the Bauer-Hamilton bootstrap. Out of
  sample most of them lose to the historical mean.
- What survives: simple yield-spread regressions, a small neural-network ensemble and an equal-weight
  combination, each around 8-10% out-of-sample R², holding up after 2015.
- Economic value after costs is positive for the best rules, but no rule clears the deflated-Sharpe
  bar, so treat it as evidence of modest predictability, not a proven strategy.
- Macro models need real-time data to be judged fairly.

The forward ledger in `reports/ledger.csv` records each month's forecasts from now on, so the claim
can be checked in public.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "research_walkthrough.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
