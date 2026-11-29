"""In-sample replications of the published results, and the Bauer-Hamilton (2018) spanning bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .curve import ns_factors, ns_yields
from .forecast import DL_MONTHS, macro_design
from .panel import Panel
from .stats import ols_fit, pca


def _rbar(panel, rows, mats=(2, 3, 4, 5)):
    return panel.rx.loc[rows, list(mats)].mean(axis=1)


def in_sample(panel: Panel, tau: pd.Series, macro: pd.DataFrame, lags: int = 12) -> pd.DataFrame:
    """R-squared of the classic regressions on the papers' own samples, using the GSW curve."""
    out = []
    F = panel.fwd

    def add(paper, sample, spec, y, X, published):
        r = ols_fit(y.to_numpy(), X.to_numpy() if hasattr(X, "to_numpy") else X, lags)
        out.append({"paper": paper, "sample": sample, "spec": spec, "r2": r["r2"], "n": r["n"],
                    "published_r2": published})

    s = slice("1964-01-31", "2003-12-31")
    idx = panel.rx.loc[s].dropna(subset=[2, 3, 4, 5]).index
    for n, pub in zip((2, 3, 4, 5), (0.32, 0.34, 0.37, 0.35)):
        add("Cochrane-Piazzesi (2005)", "1964-2003", f"rx({n}) on f(1..5)", panel.rx.loc[idx, n], F.loc[idx, [1, 2, 3, 4, 5]], pub)
    add("Cochrane-Piazzesi (2005)", "1964-2003", "average rx on f(1..5)", _rbar(panel, idx), F.loc[idx, [1, 2, 3, 4, 5]], 0.35)
    for n, pub in zip((2, 3, 4, 5), (0.16, 0.17, 0.17, 0.12)):
        add("Fama-Bliss (1987)", "1964-2003", f"rx({n}) on f({n}) - y(1)", panel.rx.loc[idx, n],
            (F.loc[idx, n] - F.loc[idx, 1]).to_frame(), pub)
    # Ludvigson-Ng: F5 = F1, F1^3, F3, F4, F8 (their selected set), with and without CP
    if macro is not None:
        D = macro_design(macro)
        j = idx.intersection(D.dropna().index)
        cpg = ols_fit(_rbar(panel, j).to_numpy(), F.loc[j, [1, 2, 3, 4, 5]].to_numpy(), lags)["beta"]
        cp = pd.Series(np.column_stack([np.ones(len(j)), F.loc[j, [1, 2, 3, 4, 5]].to_numpy()]) @ cpg, index=j)
        f5 = D.loc[j, ["F1", "F1^3", "F3", "F4", "F8"]]
        add("Ludvigson-Ng (2009)", "1964-2003", "rx(2) on macro F5", panel.rx.loc[j, 2], f5, 0.22)
        add("Ludvigson-Ng (2009)", "1964-2003", "rx(2) on CP", panel.rx.loc[j, 2], cp.to_frame(), 0.31)
        add("Ludvigson-Ng (2009)", "1964-2003", "rx(2) on CP + macro F5", panel.rx.loc[j, 2], f5.assign(cp=cp), 0.44)
        add("Ludvigson-Ng (2009)", "1964-2003", "rx(5) on CP + macro F5", panel.rx.loc[j, 5], f5.assign(cp=cp), 0.42)
    # Cieslak-Povala: yields net of trend inflation, 1971-2011
    s2 = slice("1971-11-30", "2011-12-31")
    j = panel.rx.loc[s2].dropna(subset=[2, 3, 5, 7, 10]).index.intersection(tau.dropna().index)
    y = panel.yields_years(range(1, 11)).loc[j] * 100
    C = pd.DataFrame({n: y[n] - np.polyval(np.polyfit(tau.loc[j], y[n], 1), tau.loc[j]) for n in range(1, 11)})
    X = pd.DataFrame({"c1": C[1], "cbar": C[list(range(2, 11))].mean(axis=1)})
    rb = panel.rx.loc[j, [2, 3, 5, 7, 10]].mean(axis=1)
    add("Cieslak-Povala (2015)", "1971-2011", "average rx on cycles c(1), mean c(2..10)", rb, X, 0.52)
    add("Cieslak-Povala (2015)", "1971-2011", "average rx on f(1..5) (CP benchmark)", rb, F.loc[j, [1, 2, 3, 4, 5]], 0.31)
    return pd.DataFrame(out)


def diebold_li_rmse(panel: Panel, est_start: str, fc_start: str, fc_end: str, lam: float = 0.0609,
                    horizons=(1, 6, 12), months=(3, 12, 36, 60, 120)) -> pd.DataFrame:
    """Yield forecasts from AR(1) Nelson-Siegel factors vs the random walk (Diebold & Li 2006, Table 4 design)."""
    z = panel.zeros.loc[est_start:] * 100
    fac = ns_factors(z, DL_MONTHS, lam).dropna()
    dates = fac.index
    recs = []
    for h in horizons:
        e_dl, e_rw = [], []
        for t in dates[(dates >= fc_start) & (dates <= fc_end)]:
            pos = dates.get_loc(t)
            if pos + h >= len(dates):
                break
            hist = fac.iloc[:pos + 1]
            f = []
            for j in range(3):
                s = hist.iloc[:, j].to_numpy()
                b = np.linalg.lstsq(np.column_stack([np.ones(len(s) - h), s[:-h]]), s[h:], rcond=None)[0]
                f.append(b[0] + b[1] * s[-1])
            yhat = ns_yields(np.array(f), months, lam)[0]
            yact = z.loc[dates[pos + h], list(months)].to_numpy()
            e_dl.append(yact - yhat)
            e_rw.append(yact - z.loc[t, list(months)].to_numpy())
        e_dl, e_rw = np.array(e_dl), np.array(e_rw)
        for i, m in enumerate(months):
            recs.append({"horizon": h, "maturity_m": m, "rmse_dl": float(np.sqrt(np.mean(e_dl[:, i] ** 2))),
                         "rmse_rw": float(np.sqrt(np.mean(e_rw[:, i] ** 2))), "n": len(e_dl)})
    out = pd.DataFrame(recs)
    out["ratio"] = out.rmse_dl / out.rmse_rw
    return out


def spanning_bootstrap(panel: Panel, extra: pd.DataFrame, sample=("1971-11-30", "2025-10-31"), n_boot: int = 2000,
                       seed: int = 7, mats=(2, 3, 5, 7, 10)) -> dict:
    """Bauer & Hamilton (2018): is the R-squared gain from ``extra`` predictors bigger than chance allows?

    Null: only the first three principal components of yields predict returns. Simulate the PCs from a
    VAR(1) and the extra predictors from their own VAR(1) (independent residual draws, resampled with
    replacement), rebuild yields from the PCs plus resampled fitting errors, compute excess returns,
    and compare the R-squared increase with the one in the data.
    """
    rng = np.random.default_rng(seed)
    yrs = list(range(1, 11))
    Y = panel.yields_years(yrs).loc[sample[0]:sample[1]] * 100
    E = extra.reindex(Y.index)
    ok = Y.notna().all(axis=1) & E.notna().all(axis=1)
    Y, E = Y[ok], E[ok]
    T = len(Y)
    S, L, mu, _ = pca(Y.to_numpy(), 3)
    fit_err = Y.to_numpy() - (mu + S @ L.T)

    def var1(X):
        Z = np.column_stack([np.ones(len(X) - 1), X[:-1]])
        B = np.linalg.lstsq(Z, X[1:], rcond=None)[0]
        return B, X[1:] - Z @ B

    Bs, us = var1(S)
    Be, ue = var1(E.to_numpy())

    def rx_from(Yp):  # yields in percent, columns 1..10 years, monthly rows
        p = -Yp / 100 * np.array(yrs)[None, :]
        out = []
        for n in mats:
            out.append(p[12:, n - 2] - p[:-12, n - 1] + p[:-12, 0])
        return np.mean(out, 0)

    def gain(Yp, Xe):
        r = rx_from(Yp)
        Sp, _, _, _ = pca(Yp, 3)
        A = np.column_stack([np.ones(len(r)), Sp[:-12]])
        Bm = np.column_stack([A, Xe[:-12]])
        def r2(Z):
            e = r - Z @ np.linalg.lstsq(Z, r, rcond=None)[0]
            return 1 - e @ e / ((r - r.mean()) @ (r - r.mean()))
        return r2(A), r2(Bm)

    r2a, r2b = gain(Y.to_numpy(), E.to_numpy())
    sims = []
    for _ in range(n_boot):
        s = np.zeros_like(S)
        e = np.zeros_like(E.to_numpy())
        s[0], e[0] = S[rng.integers(T)], E.to_numpy()[rng.integers(T)]
        iu, ie = rng.integers(len(us), size=T), rng.integers(len(ue), size=T)
        for t in range(1, T):
            s[t] = Bs[0] + s[t - 1] @ Bs[1:] + us[iu[t]]
            e[t] = Be[0] + e[t - 1] @ Be[1:] + ue[ie[t]]
        Yp = mu + s @ L.T + fit_err[rng.integers(T, size=T)]
        a, b = gain(Yp, e)
        sims.append(b - a)
    sims = np.array(sims)
    d = r2b - r2a
    return {"r2_pcs": float(r2a), "r2_with_extra": float(r2b), "gain": float(d),
            "boot_p95": float(np.quantile(sims, 0.95)), "boot_mean": float(sims.mean()),
            "p_value": float((sims >= d).mean()), "n": int(T - 12), "n_boot": n_boot}
