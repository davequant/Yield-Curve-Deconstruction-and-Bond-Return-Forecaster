# Results

Generated 2026-11-29 from the Fed GSW curve to 2026-11-20. Out-of-sample forecasts from 1990-01, realised returns to 2025-10. Holdout from 2015.


## Out-of-sample R² vs the historical mean, 1990 onward (%)

Bold: positive and Clark-West p < 0.05 after Holm adjustment across models.

| Model | 2y | 3y | 5y | 7y | 10y | Average |
|---|---|---|---|---|---|---|
| Expectations hypothesis (no premium) | -6.9 | -7.6 | -8.2 | -7.6 | -5.7 | -7.7 |
| Historical mean | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fama-Bliss forward spread | -1.8 | 0.8 | 5.9 | 9.3 | 10.8 | 8.3 |
| Campbell-Shiller yield spread | -1.8 | 0.7 | 6.2 | 10.6 | **13.8** | 9.4 |
| Cochrane-Piazzesi factor | -41.1 | -40.9 | -41.1 | -41.0 | -41.1 | -43.0 |
| Level, slope, curvature (PCA) | -52.4 | -46.2 | -36.6 | -29.7 | -24.1 | -33.8 |
| Dynamic Nelson-Siegel (Diebold-Li) | -54.9 | -55.6 | -57.5 | -50.7 | -34.9 | -49.2 |
| ACM affine model | -10.3 | -10.0 | -5.6 | -0.9 | 1.8 | -2.5 |
| Cycle factor (Cieslak-Povala) | -6.5 | -7.2 | -8.6 | -10.9 | -16.2 | -11.9 |
| CP + macro factors (Ludvigson-Ng) | -28.1 | -25.2 | -23.4 | -22.6 | -23.1 | -24.2 |
| Elastic net | -37.6 | -25.7 | -22.3 | -17.2 | **4.4** | -9.1 |
| Random forest | -21.0 | -21.0 | -17.8 | -14.4 | -10.3 | -15.3 |
| Neural network | -10.4 | -3.8 | **10.6** | **9.5** | **12.7** | **10.1** |
| Forecast combination | 1.3 | 2.3 | 5.5 | **10.1** | **14.8** | **9.8** |
| CP + macro factors, revised data | -38.1 | -33.1 | -28.7 | -26.2 | -24.7 | -29.0 |
| Elastic net, revised data | -12.4 | **4.7** | **3.4** | **3.1** | **2.2** | **5.2** |

## Out-of-sample R² vs the historical mean, 1990-2014 (%)

Bold: positive and Clark-West p < 0.05 after Holm adjustment across models.

| Model | 2y | 3y | 5y | 7y | 10y | Average |
|---|---|---|---|---|---|---|
| Expectations hypothesis (no premium) | -24.1 | -22.4 | -20.7 | -18.8 | -15.4 | -20.2 |
| Historical mean | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fama-Bliss forward spread | -4.1 | 0.9 | 8.9 | 13.2 | 14.8 | 11.5 |
| Campbell-Shiller yield spread | -4.1 | 0.8 | 9.7 | 16.1 | **20.1** | 14.0 |
| Cochrane-Piazzesi factor | -65.3 | -61.1 | -57.1 | -54.6 | -53.2 | -59.6 |
| Level, slope, curvature (PCA) | -83.2 | -68.6 | -49.9 | -38.1 | -28.9 | -46.0 |
| Dynamic Nelson-Siegel (Diebold-Li) | -84.9 | -86.1 | -88.4 | -77.9 | -54.0 | -77.3 |
| ACM affine model | -25.1 | -20.2 | -9.6 | -0.8 | 5.8 | -4.2 |
| Cycle factor (Cieslak-Povala) | -3.7 | **0.8** | **5.7** | **6.8** | **3.2** | **4.5** |
| CP + macro factors (Ludvigson-Ng) | -46.8 | -37.6 | -30.6 | -27.5 | -26.6 | -31.4 |
| Elastic net | -15.6 | -1.9 | **3.6** | **10.2** | **14.0** | **10.0** |
| Random forest | -38.5 | -35.7 | -29.2 | -23.8 | -18.0 | -26.2 |
| Neural network | -28.1 | -14.0 | **9.2** | **9.9** | **15.5** | **9.5** |
| Forecast combination | -8.1 | -3.2 | 3.6 | 10.9 | **17.6** | 9.4 |
| CP + macro factors, revised data | -60.9 | -49.3 | -39.1 | -33.7 | -30.1 | -39.1 |
| Elastic net, revised data | -16.0 | **4.3** | **12.8** | **19.7** | **22.6** | **19.4** |

## Out-of-sample R² vs the historical mean, Holdout 2015+ (%)

Bold: positive and Clark-West p < 0.05 after Holm adjustment across models.

| Model | 2y | 3y | 5y | 7y | 10y | Average |
|---|---|---|---|---|---|---|
| Expectations hypothesis (no premium) | 28.0 | 24.4 | 20.9 | 19.0 | 16.8 | 20.0 |
| Historical mean | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fama-Bliss forward spread | 2.7 | 0.6 | -1.0 | -0.0 | 1.6 | 1.2 |
| Campbell-Shiller yield spread | 2.7 | 0.7 | -2.0 | -2.4 | -0.8 | -0.7 |
| Cochrane-Piazzesi factor | 7.8 | 2.8 | -4.0 | -8.7 | -13.2 | -6.5 |
| Level, slope, curvature (PCA) | 10.1 | 2.4 | -5.7 | -9.9 | -13.0 | -7.2 |
| Dynamic Nelson-Siegel (Diebold-Li) | 5.7 | 10.3 | 14.3 | 13.9 | 9.3 | 12.4 |
| ACM affine model | 19.6 | 12.0 | 3.7 | -1.1 | -7.4 | 1.1 |
| Cycle factor (Cieslak-Povala) | -12.2 | -24.5 | -41.7 | -53.0 | -61.1 | -48.0 |
| CP + macro factors (Ludvigson-Ng) | 9.9 | 1.6 | -6.8 | -10.9 | -14.9 | -8.4 |
| Elastic net | -82.0 | -77.4 | -82.4 | -82.3 | -17.8 | -51.1 |
| Random forest | 14.5 | 10.9 | 8.6 | 8.0 | 7.7 | 8.7 |
| Neural network | 25.4 | 18.4 | 13.7 | 8.7 | 6.3 | 11.6 |
| Forecast combination | 20.2 | 14.3 | 9.9 | 8.2 | 8.2 | 10.6 |
| CP + macro factors, revised data | 8.1 | 2.0 | -4.7 | -8.4 | -12.3 | -6.6 |
| Elastic net, revised data | -5.0 | 5.7 | -18.5 | -36.4 | -45.0 | -26.0 |

## Duration timing: certainty-equivalent gain over the historical mean after costs (% a year)

| Model | 2y | 3y | 5y | 7y | 10y |
|---|---|---|---|---|---|
| ACM affine model | -0.61 | -0.97 | 0.01 | 0.65 | 0.24 |
| CP + macro factors (Ludvigson-Ng) | -0.75 | -1.02 | -0.94 | -1.14 | -1.46 |
| Campbell-Shiller yield spread | -0.38 | -0.17 | 0.38 | 0.77 | 0.75 |
| Cochrane-Piazzesi factor | -1.11 | -1.32 | -1.31 | -1.44 | -1.98 |
| Cycle factor (Cieslak-Povala) | 0.59 | 1.18 | 2.78 | 3.62 | 4.07 |
| Dynamic Nelson-Siegel (Diebold-Li) | -2.12 | -2.84 | -3.58 | -3.82 | -3.58 |
| Elastic net | -0.32 | 0.41 | 1.04 | 1.93 | 1.95 |
| Expectations hypothesis (no premium) | -1.18 | -1.38 | -0.93 | -0.51 | -0.23 |
| Fama-Bliss forward spread | -0.38 | -0.03 | 0.66 | 1.06 | 0.61 |
| Forecast combination | -0.18 | 0.0 | 1.01 | 1.86 | 2.13 |
| Historical mean | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Level, slope, curvature (PCA) | -1.27 | -1.47 | -1.02 | -0.61 | -0.49 |
| Neural network | 0.61 | 1.21 | 2.39 | 3.23 | 3.26 |
| Random forest | -1.75 | -2.14 | -1.96 | -1.9 | -2.03 |

## Duration timing: net Sharpe ratio

| Model | 2y | 3y | 5y | 7y | 10y |
|---|---|---|---|---|---|
| ACM affine model | 0.3 | 0.2 | 0.31 | 0.34 | 0.3 |
| CP + macro factors (Ludvigson-Ng) | 0.24 | 0.19 | 0.14 | 0.1 | 0.07 |
| Campbell-Shiller yield spread | 0.35 | 0.38 | 0.36 | 0.37 | 0.38 |
| Cochrane-Piazzesi factor | 0.08 | 0.1 | 0.04 | -0.02 | -0.05 |
| Cycle factor (Cieslak-Povala) | 0.73 | 0.72 | 0.73 | 0.69 | 0.67 |
| Dynamic Nelson-Siegel (Diebold-Li) | -0.37 | -0.36 | -0.45 | -0.47 | -0.39 |
| Elastic net | 0.41 | 0.57 | 0.49 | 0.52 | 0.47 |
| Fama-Bliss forward spread | 0.35 | 0.42 | 0.4 | 0.4 | 0.37 |
| Forecast combination | 0.47 | 0.48 | 0.51 | 0.55 | 0.52 |
| Historical mean | 0.44 | 0.41 | 0.31 | 0.24 | 0.18 |
| Level, slope, curvature (PCA) | 0.0 | 0.05 | 0.11 | 0.14 | 0.14 |
| Neural network | 0.76 | 0.75 | 0.69 | 0.66 | 0.59 |
| Random forest | -0.18 | -0.12 | -0.03 | -0.01 | -0.04 |

## Treasury ETFs: net Sharpe ratio

| Model | IEF | IEI | SHY | TLH | TLT |
|---|---|---|---|---|---|
| ACM affine model | 0.29 | 0.39 | 0.29 | 0.31 | 0.21 |
| CP + macro factors (Ludvigson-Ng) | 0.15 | 0.27 | 0.18 | 0.21 | 0.16 |
| Campbell-Shiller yield spread | 0.32 | 0.14 | -0.06 | 0.42 | 0.38 |
| Cochrane-Piazzesi factor | 0.0 | 0.15 | 0.01 | 0.06 | -0.04 |
| Cycle factor (Cieslak-Povala) | 0.38 | 0.43 | 0.54 | 0.25 | 0.34 |
| Dynamic Nelson-Siegel (Diebold-Li) | -0.4 | -0.28 | -0.41 | -0.51 | -0.37 |
| Elastic net | 0.54 | 0.36 | 0.14 | 0.41 | 0.45 |
| Fama-Bliss forward spread | 0.42 | 0.23 | -0.06 | 0.42 | 0.35 |
| Forecast combination | 0.54 | 0.59 | 0.25 | 0.48 | 0.4 |
| Historical mean | 0.24 | 0.1 | 0.15 | 0.17 | 0.2 |
| Level, slope, curvature (PCA) | 0.16 | 0.18 | -0.05 | 0.36 | 0.09 |
| Neural network | 0.71 | 0.88 | 0.74 | 0.74 | 0.56 |
| Random forest | 0.18 | 0.13 | -0.11 | 0.15 | 0.14 |

## Treasury ETFs: certainty-equivalent gain over the historical mean (% a year)

| Model | IEF | IEI | SHY | TLH | TLT |
|---|---|---|---|---|---|
| ACM affine model | 0.41 | 1.54 | 0.21 | 1.07 | -1.46 |
| CP + macro factors (Ludvigson-Ng) | -0.76 | 1.02 | 0.03 | 0.34 | -1.69 |
| Campbell-Shiller yield spread | 0.55 | 0.33 | -0.47 | 1.91 | 0.71 |
| Cochrane-Piazzesi factor | -1.08 | 0.51 | -0.28 | -0.53 | -2.41 |
| Cycle factor (Cieslak-Povala) | 1.06 | 1.59 | 0.57 | 0.35 | 0.18 |
| Dynamic Nelson-Siegel (Diebold-Li) | -2.7 | -1.35 | -1.2 | -1.73 | -2.93 |
| Elastic net | 2.22 | 1.39 | -0.04 | 1.81 | 1.7 |
| Expectations hypothesis (no premium) | -0.37 | 0.32 | -0.22 | 0.16 | -0.01 |
| Fama-Bliss forward spread | 1.43 | 0.84 | -0.47 | 1.94 | 0.42 |
| Forecast combination | 2.02 | 2.24 | 0.17 | 2.08 | 1.5 |
| Historical mean | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Level, slope, curvature (PCA) | -0.34 | 0.6 | -0.37 | 1.45 | -1.24 |
| Neural network | 3.86 | 3.86 | 1.14 | 4.69 | 3.02 |
| Random forest | -0.5 | 0.31 | -0.58 | -0.23 | -1.17 |

## In-sample replications (GSW curve)

| paper | sample | spec | r2 | published_r2 |
|---|---|---|---|---|
| Cochrane-Piazzesi (2005) | 1964-2003 | rx(2) on f(1..5) | 0.203 | 0.32 |
| Cochrane-Piazzesi (2005) | 1964-2003 | rx(3) on f(1..5) | 0.227 | 0.34 |
| Cochrane-Piazzesi (2005) | 1964-2003 | rx(4) on f(1..5) | 0.245 | 0.37 |
| Cochrane-Piazzesi (2005) | 1964-2003 | rx(5) on f(1..5) | 0.258 | 0.35 |
| Cochrane-Piazzesi (2005) | 1964-2003 | average rx on f(1..5) | 0.242 | 0.35 |
| Fama-Bliss (1987) | 1964-2003 | rx(2) on f(2) - y(1) | 0.12 | 0.16 |
| Fama-Bliss (1987) | 1964-2003 | rx(3) on f(3) - y(1) | 0.12 | 0.17 |
| Fama-Bliss (1987) | 1964-2003 | rx(4) on f(4) - y(1) | 0.119 | 0.17 |
| Fama-Bliss (1987) | 1964-2003 | rx(5) on f(5) - y(1) | 0.117 | 0.12 |
| Ludvigson-Ng (2009) | 1964-2003 | rx(2) on macro F5 | 0.205 | 0.22 |
| Ludvigson-Ng (2009) | 1964-2003 | rx(2) on CP | 0.199 | 0.31 |
| Ludvigson-Ng (2009) | 1964-2003 | rx(2) on CP + macro F5 | 0.325 | 0.44 |
| Ludvigson-Ng (2009) | 1964-2003 | rx(5) on CP + macro F5 | 0.343 | 0.42 |
| Cieslak-Povala (2015) | 1971-2011 | average rx on cycles c(1), mean c(2..10) | 0.469 | 0.52 |
| Cieslak-Povala (2015) | 1971-2011 | average rx on f(1..5) (CP benchmark) | 0.196 | 0.31 |

## Bauer-Hamilton spanning bootstrap

| test | r2_pcs | r2_with_extra | gain | boot_p95 | p_value |
|---|---|---|---|---|---|
| Cochrane-Piazzesi: forward PCs 4-5 | 0.159 | 0.202 | 0.043 | 0.036 | 0.026 |
| Ludvigson-Ng: macro F1, F1^3, F3, F4, F8 | 0.159 | 0.237 | 0.078 | 0.039 | 0.002 |
| Ludvigson-Ng: all 8 macro factors | 0.159 | 0.275 | 0.117 | 0.1 | 0.022 |
| Cieslak-Povala: trend inflation | 0.159 | 0.368 | 0.209 | 0.094 | 0.002 |

## Diebold-Li yield forecasts: RMSE ratio to the random walk (below 1 = better)

| sample | horizon | 3 | 12 | 36 | 60 | 120 |
|---|---|---|---|---|---|---|
| 1990 onward | 1 | 1.206 | 1.254 | 1.217 | 1.217 | 1.064 |
| 1990 onward | 6 | 1.264 | 1.334 | 1.339 | 1.305 | 1.144 |
| 1990 onward | 12 | 1.217 | 1.256 | 1.33 | 1.351 | 1.241 |
| 1994-2000 (Diebold-Li) | 1 | 0.99 | 1.026 | 0.999 | 1.005 | 1.023 |
| 1994-2000 (Diebold-Li) | 6 | 0.953 | 0.941 | 0.949 | 0.99 | 1.014 |
| 1994-2000 (Diebold-Li) | 12 | 0.878 | 0.882 | 0.987 | 1.107 | 1.216 |

## 2s5s10s butterfly

| sharpe_gross | sharpe_net | bp_per_year_net | bp_per_year_gross | trades | time_in_market | sharpe_net_holdout | bp_per_year_net_holdout | start |
|---|---|---|---|---|---|---|---|---|
| 0.355 | 0.104 | 2.348 | 8.002 | 143 | 0.483 | -0.462 | -8.185 | 1973-08-21 |

## References

- Fama & Bliss (1987). *The information in long-maturity forward rates*. American Economic Review 77(4). https://www.jstor.org/stable/1814541
- Campbell & Shiller (1991). *Yield spreads and interest rate movements: a bird's eye view*. Review of Economic Studies 58(3). https://doi.org/10.2307/2298008
- Cochrane & Piazzesi (2005). *Bond risk premia*. American Economic Review 95(1). https://doi.org/10.1257/0002828053828581
- Diebold & Li (2006). *Forecasting the term structure of government bond yields*. Journal of Econometrics 130(2). https://doi.org/10.1016/j.jeconom.2005.03.005
- Gurkaynak, Sack & Wright (2007). *The U.S. Treasury yield curve: 1961 to the present*. Journal of Monetary Economics 54(8). https://www.federalreserve.gov/data/nominal-yield-curve.htm
- Ludvigson & Ng (2009). *Macro factors in bond risk premia*. Review of Financial Studies 22(12). https://doi.org/10.1093/rfs/hhp081
- Thornton & Valente (2012). *Out-of-sample predictions of bond excess returns and forward rates*. Review of Financial Studies 25(10). https://doi.org/10.1093/rfs/hhs102
- Adrian, Crump & Moench (2013). *Pricing the term structure with linear regressions*. Journal of Financial Economics 110(1). https://www.newyorkfed.org/research/data_indicators/term-premia-tabs
- Cieslak & Povala (2015). *Expected returns in Treasury bonds*. Review of Financial Studies 28(10). https://doi.org/10.1093/rfs/hhv032
- McCracken & Ng (2016). *FRED-MD: a monthly database for macroeconomic research*. Journal of Business & Economic Statistics 34(4). https://www.stlouisfed.org/research/economists/mccracken/fred-databases
- Bauer & Hamilton (2018). *Robust bond risk premia*. Review of Financial Studies 31(2). https://doi.org/10.1093/rfs/hhx102
- Ghysels, Horan & Moench (2018). *Forecasting through the rearview mirror: data revisions and bond return predictability*. Review of Financial Studies 31(2). https://www.newyorkfed.org/research/staff_reports/sr581.html
- Gargano, Pettenuzzo & Timmermann (2019). *Bond return predictability: economic value and links to the macroeconomy*. Management Science 65(2). https://doi.org/10.1287/mnsc.2017.2829
- Bianchi, Buchner & Tamoni (2021). *Bond risk premiums with machine learning*. Review of Financial Studies 34(2). https://doi.org/10.1093/rfs/hhaa062
- Clark & West (2007). *Approximately normal tests for equal predictive accuracy in nested models*. Journal of Econometrics 138(1). https://doi.org/10.1016/j.jeconom.2006.05.023
- Campbell & Thompson (2008). *Predicting excess stock returns out of sample*. Review of Financial Studies 21(4). https://doi.org/10.1093/rfs/hhm055
- Bailey & Lopez de Prado (2014). *The deflated Sharpe ratio*. Journal of Portfolio Management 40(5). https://doi.org/10.3905/jpm.2014.40.5.094
