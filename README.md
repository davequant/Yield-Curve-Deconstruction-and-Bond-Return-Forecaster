[![CurveCast: yield curve deconstruction and bond return forecasts](docs/images/curvecast-banner.png)](https://curvecast.streamlit.app/)

# Yield Curve Deconstruction and Bond Return Forecaster

The US Treasury curve taken apart into level, slope, curvature and term
premium, then thirteen models that forecast the next year's excess return on
Treasury zeros, raced month by month from 1990 to 2026 on data that was
available at the time. Every forecast is scored against the historical mean,
tested for luck, turned into a trading rule after costs, and checked against
the published papers.

**Live app: [curvecast.streamlit.app](https://curvecast.streamlit.app/)**
([tour below](#app-tour))

> **Backtested results are not a guarantee of future performance.** Everything
> below is a research study on historical data, not a record of real trades.
> Read the [limitations](#limitations) before relying on any number.

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Results](#results)
- [App tour](#app-tour)
- [Deploy the app on Streamlit Community Cloud](#deploy-the-app-on-streamlit-community-cloud)
- [Method](#method)
- [Data](#data)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)

## What it does

**Deconstruction.** Zero yields at every monthly maturity are rebuilt from the
Federal Reserve's daily Svensson curve (Gürkaynak, Sack and Wright 2007). On
top of that the package fits:

- principal components (level, slope, curvature) and Nelson-Siegel factors;
- its own Adrian-Crump-Moench (2013) affine term structure model, which splits
  each long yield into expected short rates and a term premium. It tracks the
  New York Fed's published ACM series with a correlation of 0.999;
- its own Svensson fit to FRED's constant-maturity par yields, used for today's
  curve and checked against the Fed's.

**The forecast race.** Each month from January 1990, every model is estimated
on data up to that month only and forecasts the next 12 months' log excess
return on 2, 3, 5, 7 and 10-year zeros.

| Model | Predictors | Source |
|---|---|---|
| Expectations hypothesis | None: the term premium is zero | |
| Historical mean | Average past excess return (the benchmark) | Campbell & Thompson (2008) |
| Fama-Bliss | Forward spread for that maturity | Fama & Bliss (1987) |
| Campbell-Shiller | Yield spread for that maturity | Campbell & Shiller (1991) |
| Cochrane-Piazzesi | One tent-shaped factor from five forwards | Cochrane & Piazzesi (2005) |
| PCA | First three principal components of yields | Litterman & Scheinkman |
| Diebold-Li | Dynamic Nelson-Siegel factors, AR(1) forecasts | Diebold & Li (2006) |
| ACM | Prices of risk from the affine model | Adrian, Crump & Moench (2013) |
| Cycle factor | Forwards net of trend inflation | Cieslak & Povala (2015) |
| Ludvigson-Ng | Cochrane-Piazzesi plus macro factors from 128 FRED-MD series | Ludvigson & Ng (2009) |
| Elastic net | Forwards, PCs and macro factors, cross-validated | Bianchi, Büchner & Tamoni (2021) |
| Random forest | Same inputs | Bianchi, Büchner & Tamoni (2021) |
| Neural network | Same inputs, ensemble of five small networks | Bianchi, Büchner & Tamoni (2021) |
| Forecast combination | Equal-weight average of ten models | Gargano, Pettenuzzo & Timmermann (2019) |

**What makes it different from most public bond-forecasting repos:**

- **Real-time macro data.** From August 1999 the macro models use the FRED-MD
  vintage that was actually published each month (327 vintages), lagged one
  month, and the same models are also run on today's revised data to show the
  difference.
- **No look-ahead in the targets.** An annual return is only known a year
  later, so the last 12 months of targets are masked when each model is fitted.
  Unit tests check that changing any data after the forecast date leaves every
  forecast unchanged.
- **Proper tests.** Out-of-sample R² against the historical mean, Clark-West
  and Diebold-Mariano tests with Newey-West errors, a Holm adjustment across
  models, results by period and a 2015+ holdout.
- **Money, not just R².** Each forecast drives a mean-variance duration-timing
  rule with trading costs, the same signals time five real Treasury ETFs, and a
  PCA-hedged 2s5s10s butterfly is tested as a relative-value trade. Sharpe
  ratios are deflated for every model and maturity tried.
- **Replications.** The papers' in-sample regressions on their own samples, the
  Bauer-Hamilton (2018) spanning bootstrap and the Diebold-Li yield-forecast
  test against the random walk.
- **A forward ledger.** A monthly GitHub workflow appends each model's new
  forecasts to [`reports/ledger.csv`](reports/ledger.csv). Rows are never
  edited, so the results can be checked in public as they come in.

## Quick start

Requirements: Python 3.11+ and `make` (macOS/Linux; on Windows use WSL or the
`pip` commands below).

```bash
git clone https://github.com/davequant/Yield-Curve-Deconstruction-and-Bond-Return-Forecaster
cd Yield-Curve-Deconstruction-and-Bond-Return-Forecaster
make all          # venv + install + download data + every forecast + report
```

`make all` downloads about 320 MB (mostly the FRED-MD vintages), then the
forecasts take about 20 minutes on 4 cores. It writes
[`reports/RESULTS.md`](reports/RESULTS.md) with every table. Other targets:

| Command | What it does |
|---|---|
| `make data` | Download the Fed curve, NY Fed ACM, FRED, FRED-MD vintages and ETF prices into `data/` |
| `make forecast` | The out-of-sample race, the revised-data runs and four extra neural-network seeds |
| `make report` | Scores, strategies, replications and bootstrap into `reports/` and `RESULTS.md` |
| `make ledger` | Append this month's forecasts to `reports/ledger.csv` and print them |
| `make app` | Streamlit app at http://localhost:8501 (results page plus dashboard) |
| `make notebook` | Re-run the research walkthrough notebook |
| `make web` | Static results page at http://localhost:8000 |
| `make test` | Offline unit tests, including look-ahead tests |
| `make lint` | Ruff |

Without `make`:

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,app]"
ycbr all
```

No API keys are needed. All settings live in
[`configs/default.toml`](configs/default.toml).

## Results

Fed curve to 2026-11-20. Forecasts from January 1990; the last realised annual
return is for October 2025. The holdout starts in 2015.

**Out-of-sample R² against the historical mean (%), average across the five
maturities.** Bold: positive and significant (Clark-West, Holm-adjusted
p < 0.05).

| Model | 1990 onward | 1990-2014 | Holdout 2015+ |
|---|---|---|---|
| Neural network | **10.1** | 9.5 | 11.6 |
| Forecast combination | **9.8** | 9.4 | 10.6 |
| Campbell-Shiller yield spread | 9.4 | 14.0 | −0.7 |
| Fama-Bliss forward spread | 8.3 | 11.5 | 1.2 |
| ACM affine model | −2.5 | −4.2 | 1.1 |
| Expectations hypothesis | −7.7 | −20.2 | 20.0 |
| Elastic net | −9.1 | 10.0 | −51.1 |
| Cycle factor (Cieslak-Povala) | −11.9 | 4.5 | −48.0 |
| Random forest | −15.3 | −26.2 | 8.7 |
| Ludvigson-Ng (CP + macro) | −24.2 | −31.4 | −8.4 |
| Level, slope, curvature (PCA) | −33.8 | −46.0 | −7.2 |
| Cochrane-Piazzesi | −43.0 | −59.6 | −6.5 |
| Diebold-Li | −49.2 | −77.3 | 12.4 |

What that means:

- **A little predictability survives, and it is not where the famous papers
  put it.** A small neural-network ensemble and an equal-weight forecast
  combination beat the historical mean by about 10% of the variance from 1990,
  significantly, and hold that level after 2015 (where ten years of data are
  too few for significance on their own). Four more network seeds score 10% to
  15%, so the headline network is not a lucky draw. The plain Campbell-Shiller
  yield spread is next and is significant at 10 years (13.8%), but it has
  faded since 2015.
- **The famous factors fail out of sample.** Cochrane-Piazzesi, Diebold-Li, PCA
  and Ludvigson-Ng lose badly to the historical mean, as Thornton and Valente
  (2012) found. In sample they still look strong: on their own samples they
  reach R² of 0.12 to 0.47, and every extra predictor passes the Bauer-Hamilton bootstrap.
- **Revised data flatter some macro models.** From 1999-08, the elastic net
  scores −32.5% with the macro data as first published and −9.7% with today's
  revised data. Ludvigson-Ng is poor either way (−26.3% and −33.9%).
- **The holdout is unusual.** Bond returns after 2015 were mostly negative, so
  forecasting a zero premium (the expectations hypothesis) scores +20%.
- **Money after costs: positive, not proven.** Timing the 10-year zero
  (risk aversion 5, weights −1 to 2, 2 bp per unit traded), the best rules add
  this much certainty-equivalent return a year over an investor using the
  historical mean:

  | Rule, 10-year zero | CER gain / yr | Net Sharpe | Holdout CER gain | Holdout Sharpe | Deflated Sharpe |
  |---|---|---|---|---|---|
  | Cycle factor | +4.07% | 0.67 | +2.91% | 0.24 | 0.30 |
  | Neural network | +3.26% | 0.59 | +4.66% | 0.48 | 0.15 |
  | Forecast combination | +2.13% | 0.52 | +3.42% | 0.29 | 0.06 |
  | Historical mean | 0 | 0.18 | 0 | −0.15 | – |

  Buying and holding the 10-year zero had a Sharpe ratio of 0.37 from 1990
  and −0.19 since 2015. No rule reaches a deflated Sharpe ratio of 0.95 once
  every model and maturity tried is counted. The cycle factor has a negative R²
  yet the largest gain: its sign is right more often than its size.
- **On real ETFs** (SHY, IEF and TLT from 2005, IEI and TLH from 2010; 2 bp per
  unit traded) the neural network times every fund with a net Sharpe ratio of
  0.56 to 0.88, against 0.04 to 0.20 for buying and holding, and 0.35 to 0.69
  in the holdout.
- **The butterfly doesn't pay.** The PCA-hedged 2s5s10s fly earns about 8 bp of
  yield a year before costs and 2 bp after (net Sharpe 0.10). Most of that came
  in 1979-1982, and it has lost money since 2015.
- **The term premium** on the 10-year is about 0.75% today (our ACM model; the
  NY Fed's is 0.68%), up from about −1.2% in 2020.

The full tables, by maturity and period, are in
[`reports/RESULTS.md`](reports/RESULTS.md) and on the results page.

## App tour

The app opens on the results page; the **Dashboard** tab at the top has eight
interactive pages. On each load it downloads today's Treasury curve from FRED
and the Fed. Screenshots use the app's dark theme.

**Results page.** The verdicts first, then today's curve and forecasts, the
10-year yield split into expected rates and term premium, the principal
components, the forecast race by period, cumulative error plots,
real-time against revised data, money after costs with a cost slider, ETFs, the
butterfly, the published-results checks, curve-fit quality and the forward
ledger.

![Results page](docs/images/app-results.png)

![Today's curve and the latest forecasts](docs/images/app-results-curve.png)

![The forecast race on the results page](docs/images/app-results-race.png)

![Money after costs on the results page](docs/images/app-results-money.png)

**Curve explorer.** The Fed's zero or forward curve on any month end since
1961, compared with a second date, and the Nelson-Siegel level, slope and
curvature through time.

![Curve explorer](docs/images/app-1-curve-explorer.png)

**Term premium.** The 2, 5 or 10-year yield split into expected short rates and
term premium by our ACM model, next to the NY Fed's ACM and Kim-Wright
estimates.

![Term premium](docs/images/app-2-term-premium.png)

**Forecast race.** Out-of-sample R² for every model by period and maturity,
with significance, forecasts against realised returns, and the cumulative
squared-error gain over the historical mean.

![Forecast race](docs/images/app-3-forecast-race.png)

**Duration timing.** One model on one maturity: re-price trading costs with a
slider and see growth of $1 before and after costs against the
historical-mean investor, the weight held, and the saved results by period.

![Duration timing](docs/images/app-4-duration-timing.png)

**Treasury ETFs.** Growth of $1 for any set of models on each ETF, with the
statistics table.

![Treasury ETFs](docs/images/app-5-treasury-etfs.png)

**Butterfly.** Cumulative P&L of the 2s5s10s trade before and after costs, and
its z-score signal.

![Butterfly](docs/images/app-6-butterfly.png)

**Published results.** The in-sample replications, the Bauer-Hamilton
bootstrap, the Diebold-Li random-walk test and our curve fit against the Fed's.

![Published results](docs/images/app-7-published-results.png)

**Forward ledger.** Each month's forecasts as they were written down, scored
once the year has passed.

![Forward ledger](docs/images/app-8-forward-ledger.png)

## Deploy the app on Streamlit Community Cloud

The repository already has everything the app needs: `streamlit_app.py`,
`requirements.txt`, the dark theme in `.streamlit/config.toml`, and the saved
study in `reports/`. The free plan allows one private app, so make the
repository public first.

1. On GitHub, open the repository, click **Settings**, scroll to the
   **Danger Zone** at the bottom, click **Change visibility**, choose
   **Make public** and confirm.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
3. Click **Create app**, then **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `davequant/Yield-Curve-Deconstruction-and-Bond-Return-Forecaster`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
   - **App URL:** `curvecast`
5. Open **Advanced settings** and choose a Python version: 3.11 to 3.14 all
   work (CI tests 3.11 and 3.14). No secrets are needed.
6. Click **Deploy**. The first build takes about five minutes.

If you pick a different app address, change the two `curvecast.streamlit.app`
links at the top of this README. Each month the ledger workflow commits to
`main`, and Streamlit Cloud rebuilds the app with the new forecasts.

## Method

**Curve and returns.** Zero yields come from the GSW parameters at month ends,
never beyond the longest bond the Fed used that day. With log prices
p(n) = −n·y(n), the annual excess return on an n-year zero is
rx(n, t+1) = p(n−1, t+1) − p(n, t) − y(1, t), stored at the forecast date t.
The study sample starts in November 1971, when the curve first reaches
10 years.

**Estimation.** Expanding windows with at least ten years of data. Each month t
a model is fitted on rows up to t − 12, the last rows whose annual returns are
known at t. Machine-learning models are refitted every 12 months with
time-series cross-validation (a 12-month gap between folds); the linear models
every month. Hyperparameters and inputs were set before the first
out-of-sample run.

**Macro data.** FRED-MD series are transformed as McCracken and Ng (2016)
specify, outliers beyond 10 interquartile ranges removed, and eight factors
estimated by EM principal components. In real time the factors are
re-estimated in each month's vintage; Ludvigson-Ng's regressors are then chosen
by BIC over the factors and F1 cubed. Trend inflation for the cycle factor is a
discounted moving average of core CPI inflation (v = 0.987, 120 months).

**ACM model.** Five principal components of 3 to 120-month yields, a VAR(1),
excess-return regressions for 6 to 120-month bonds, and bond-price recursions
under the physical and risk-neutral measures. The term premium is the gap
between the fitted yield and the risk-neutral yield.

**Scoring.** R²_OS = 1 − SSE(model) / SSE(historical mean). Clark-West (2007)
for nested models and Diebold-Mariano, both with Newey-West(12) errors because
overlapping annual returns are autocorrelated. Holm adjustment across models.
Periods: 1990 onward, 1990-2014, 2015+, each decade, zero rates, the 2022 hikes,
recessions and expansions (NBER), and the real-time vintage era.

**Duration timing.** Each month the weight in one zero is
w = forecast / (γ · variance), with γ = 5, the monthly forecast and the last
60 months' variance, clipped to [−1, 2]. It earns the next month's excess
return. Costs per unit of notional traded: 0.5 bp (2-year), 0.7 bp (3-year),
1 bp (5-year), 1.5 bp (7-year), 2 bp (10-year), with a sweep up to 20 bp. The
certainty-equivalent gain is against the same investor using the historical
mean. The deflated Sharpe ratio (Bailey and López de Prado 2014) counts every
model-maturity rule tested.

**ETFs.** SHY, IEI, IEF, TLH and TLT are matched to the 2, 5, 7, 10 and 10-year
forecasts, scaled by the ratio of each fund's duration to the zero's, with a
36-month variance and 2 bp per unit traded. Returns are over 3-month bills.

**Butterfly.** Each day the 5-year yield is regressed on the 2 and 10-year
yields over the last 504 days. The trade enters when the residual's z-score
passes ±1.5, exits at 0 or after 63 days, trades the next day, and pays 0.5 bp
per leg per side. P&L is in basis points of yield on a body DV01 of one.

**Change after the first run (disclosed).** The first full run produced
Ludvigson-Ng forecasts of −300% in April and May 2020, from the cubed first
macro factor. Since then each month's macro regressors are clipped to the range
seen in that model's training window, and the race was re-run. Nothing else was
changed after seeing results.

## Data

All data is free and downloaded by `make data`. Nothing in `data/` is
committed.

| Data | What | Source |
|---|---|---|
| Fed GSW curve | Daily Svensson parameters and zero yields, 1961 to today | [Federal Reserve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) |
| ACM term premia | Monthly 1 to 10-year term premia | [New York Fed](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs) |
| Treasury par yields | Constant-maturity yields, 1 month to 30 years | FRED (H.15) |
| Other FRED series | Core and headline CPI, bill rates, NBER recessions, Kim-Wright term premium, HY spread, VIX | FRED |
| FRED-MD | 128 macro series, current and every monthly vintage since 1999-08 | [St. Louis Fed](https://www.stlouisfed.org/research/economists/mccracken/fred-databases) |
| Treasury ETFs | SHY, IEI, IEF, TLH, TLT adjusted closes | Yahoo Finance |

## Repository layout

```
configs/            settings (default.toml)
src/ycbr/           the package: data, curve, panel, stats, macro, acm, forecast,
                    pipeline, evaluate, strategy, replication, study, report,
                    ledger, live, webpage, cli
streamlit_app.py    app entry point (results page)
views/dashboard.py  the eight dashboard pages
web/                results page template
notebooks/          research walkthrough (generated by scripts/make_notebook.py)
reports/            saved study: forecasts, scores, strategies, tables, RESULTS.md, ledger
tests/              offline unit tests on synthetic data
docs/images/        banner and app screenshots
```

## Limitations

- **One country, one sample.** US Treasuries from 1990, a period dominated by
  falling rates and then the 2022 shock. The holdout has ten years of
  overlapping annual returns, about ten independent observations.
- **A smoothed curve.** GSW is a fitted curve, not traded bonds. It damps the
  small curve wiggles the Cochrane-Piazzesi factor relies on, which partly
  explains why our in-sample R² for that factor (0.24) is below the paper's
  (0.35, on Fama-Bliss CRSP bonds).
- **Zeros are not tradable as such.** The timing results assume you can trade
  a constant-maturity zero at the stated cost, with no financing spread,
  margin or taxes. The ETF results are closer to practice.
- **Macro vintages start in 1999.** Before that the macro models use revised
  data, which the vintage comparison shows can flatter them.
- **Many tests.** The Holm adjustment and the deflated Sharpe ratio reduce
  luck; they don't remove it. One model change was made after the first run
  (see Method).
- **Not advice.** This is research code. Backtested results do not guarantee
  future performance.
