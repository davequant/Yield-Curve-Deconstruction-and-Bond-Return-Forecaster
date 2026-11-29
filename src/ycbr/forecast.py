"""Out-of-sample forecasts of annual bond excess returns.

Every model is re-estimated each month t using only:

- curve data up to t,
- macro data up to t-1 (one-month publication lag), from the FRED-MD vintage
  published in month t when one exists (1999-08 onward),
- excess-return targets that have fully realised by t, i.e. bought at t-12
  or earlier (the last 12 rows are masked, otherwise annual overlapping
  returns leak the future into the fit).

The forecast made at t is for rx(n) from t to t+12, for each maturity n.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .acm import fit_acm
from .curve import ns_factors, ns_yields
from .panel import Panel
from .stats import pca

log = logging.getLogger(__name__)

LABELS = {
    "eh": "Expectations hypothesis (no premium)",
    "hist_mean": "Historical mean",
    "fama_bliss": "Fama-Bliss forward spread",
    "campbell_shiller": "Campbell-Shiller yield spread",
    "cp": "Cochrane-Piazzesi factor",
    "pca3": "Level, slope, curvature (PCA)",
    "diebold_li": "Dynamic Nelson-Siegel (Diebold-Li)",
    "acm": "ACM affine model",
    "cycle": "Cycle factor (Cieslak-Povala)",
    "ln_macro": "CP + macro factors (Ludvigson-Ng)",
    "enet": "Elastic net",
    "forest": "Random forest",
    "mlp": "Neural network",
    "combo": "Forecast combination",
    "ln_macro_revised": "CP + macro factors, revised data",
    "enet_revised": "Elastic net, revised data",
}
GROUPS = {
    "eh": "Benchmark", "hist_mean": "Benchmark", "fama_bliss": "Classic", "campbell_shiller": "Classic", "cp": "Classic",
    "pca3": "Curve factors", "diebold_li": "Curve factors", "acm": "Curve factors",
    "cycle": "Macro", "ln_macro": "Macro", "enet": "Machine learning", "forest": "Machine learning",
    "mlp": "Machine learning", "combo": "Combination",
}
COMBO_MEMBERS = ["fama_bliss", "cp", "pca3", "diebold_li", "acm", "cycle", "ln_macro", "enet", "forest", "mlp"]


@dataclass
class Inputs:
    panel: Panel
    tau: pd.Series                       # Cieslak-Povala trend inflation, already lagged to be usable at t
    macro_final: pd.DataFrame | None     # latest-vintage factors, lagged
    macro_rt: dict = field(default_factory=dict)   # {t: factor history known at t (unlagged)} or None
    macro_lag: int = 1
    maturities: tuple = (2, 3, 5, 7, 10)
    horizon: int = 12
    start: pd.Timestamp = pd.Timestamp("1971-11-30")

    def macro_at(self, t: pd.Timestamp, rows: pd.DatetimeIndex, realtime: bool) -> pd.DataFrame | None:
        """Macro factors for the given rows as they could be known at t."""
        hist = self.macro_rt.get(t) if realtime else None
        if hist is None:
            if self.macro_final is None:
                return None
            return self.macro_final.reindex(rows)
        h = hist.copy()
        h.index = h.index + pd.offsets.MonthEnd(self.macro_lag)
        return h.reindex(h.index.union(rows)).ffill().reindex(rows)


def _train_rows(inp: Inputs, t: pd.Timestamp) -> pd.DatetimeIndex:
    idx = inp.panel.index
    pos = idx.get_loc(t)
    rows = idx[(idx >= inp.start) & (np.arange(len(idx)) <= pos - inp.horizon)]
    return rows


def _targets(inp: Inputs, rows) -> np.ndarray:
    return inp.panel.rx.loc[rows, list(inp.maturities)].to_numpy(float)


def _ols_multi(X: np.ndarray, Y: np.ndarray):
    Z = np.column_stack([np.ones(len(X)), X])
    ok = np.isfinite(Z).all(axis=1) & np.isfinite(Y).all(axis=1)
    return np.linalg.lstsq(Z[ok], Y[ok], rcond=None)[0]


def _apply(beta, x):
    return np.concatenate([[1.0], np.atleast_1d(x)]) @ beta


# ----------------------------------------------------------------------------- yield-only models

def f_eh(inp, t, rows):
    return np.zeros(len(inp.maturities))


def f_hist_mean(inp, t, rows):
    return np.nanmean(_targets(inp, rows), 0)


def f_fama_bliss(inp, t, rows):
    p, out = inp.panel, []
    for j, n in enumerate(inp.maturities):
        x = (p.fwd[n] - p.fwd[1])
        b = _ols_multi(x.loc[rows].to_numpy()[:, None], _targets(inp, rows)[:, [j]])
        out.append(_apply(b, x.loc[t])[0])
    return np.array(out)


def f_campbell_shiller(inp, t, rows):
    p, out = inp.panel, []
    y = p.yields_years(range(1, 11))
    for j, n in enumerate(inp.maturities):
        x = y[n] - y[1]
        b = _ols_multi(x.loc[rows].to_numpy()[:, None], _targets(inp, rows)[:, [j]])
        out.append(_apply(b, x.loc[t])[0])
    return np.array(out)


def cp_factor(inp: Inputs, rows, t, cols=(1, 2, 3, 4, 5)):
    """Cochrane-Piazzesi: average rx(2..5) on forwards f(1..5); returns (factor on rows, factor at t)."""
    F = inp.panel.fwd[list(cols)]
    rbar = inp.panel.rx.loc[rows, [2, 3, 4, 5]].mean(axis=1).to_numpy()
    g = _ols_multi(F.loc[rows].to_numpy(), rbar[:, None])
    fac = np.column_stack([np.ones(len(rows)), F.loc[rows].to_numpy()]) @ g
    return fac[:, 0], float(_apply(g, F.loc[t].to_numpy())[0])


def f_cp(inp, t, rows):
    fr, ft = cp_factor(inp, rows, t)
    b = _ols_multi(fr[:, None], _targets(inp, rows))
    return _apply(b, ft)


def f_pca3(inp, t, rows, k=3):
    y = inp.panel.yields_years(range(1, 11)) * 100
    hist = y.loc[:t].loc[inp.start:]
    S, L, mu, _ = pca(hist.to_numpy(), k)
    S = pd.DataFrame(S, index=hist.index)
    b = _ols_multi(S.loc[rows].to_numpy(), _targets(inp, rows))
    return _apply(b, S.loc[t].to_numpy())


DL_MONTHS = [3, 6, 9, 12, 15, 18, 21, 24, 30, 36, 48, 60, 72, 84, 96, 108, 120]


def dl_forecast_yields(inp, t, months, lam=0.0609, h=12):
    """Diebold-Li: AR(1) on each Nelson-Siegel factor, iterated h steps; forecast yields (decimal)."""
    z = inp.panel.zeros
    fac = ns_factors(z.loc[inp.start:t], DL_MONTHS, lam).dropna()
    beta_t = fac.iloc[-1].to_numpy()
    fc = []
    for j in range(3):
        s = fac.iloc[:, j].to_numpy()
        # direct h-step regression (Diebold-Li's own forecasting equation): b(t+h) on b(t)
        b = np.linalg.lstsq(np.column_stack([np.ones(len(s) - h), s[:-h]]), s[h:], rcond=None)[0]
        fc.append(b[0] + b[1] * beta_t[j])
    return ns_yields(np.array(fc), months, lam)[0]


def f_diebold_li(inp, t, rows, lam=0.0609):
    z = inp.panel.zeros
    months = [12 * n - 12 for n in inp.maturities]
    yf = dl_forecast_yields(inp, t, months, lam)
    n = np.array(inp.maturities, float)
    return n * z.loc[t, [12 * int(k) for k in inp.maturities]].to_numpy() - (n - 1) * yf - z.loc[t, 12]


def f_acm(inp, t, rows, K=5):
    z = inp.panel.zeros.loc[inp.start:t]
    m = fit_acm(z.iloc[:, :120], K)
    X = m.state(z.iloc[[-1]])[0]
    out = []
    for n in inp.maturities:
        ep = m.expected_logprice(X, 12 * n - 12, 12)
        p_now = -z.iloc[-1][12 * n] * n
        out.append(ep - p_now - z.iloc[-1][12])
    return np.array(out)


# ----------------------------------------------------------------------------- macro models

def cycle_factor(inp, rows, t):
    """Cieslak-Povala: yields net of trend inflation; cf = projection of mean rx on c(1) and mean cycle."""
    y = inp.panel.yields_years(range(1, 11)) * 100
    tau = inp.tau
    allr = rows.append(pd.DatetimeIndex([t]))
    C = {}
    for n in range(1, 11):
        b = _ols_multi(tau.loc[rows].to_numpy()[:, None], y.loc[rows, [n]].to_numpy())
        C[n] = y.loc[allr, n].to_numpy() - (b[0, 0] + b[1, 0] * tau.loc[allr].to_numpy())
    X = np.column_stack([C[1], np.mean([C[n] for n in range(2, 11)], 0)])
    rbar = inp.panel.rx.loc[rows, list(inp.maturities)].mean(axis=1).to_numpy()
    g = _ols_multi(X[:-1], rbar[:, None])
    cf = np.column_stack([np.ones(len(X)), X]) @ g
    return cf[:-1, 0], float(cf[-1, 0])


def f_cycle(inp, t, rows):
    fr, ft = cycle_factor(inp, rows, t)
    b = _ols_multi(fr[:, None], _targets(inp, rows))
    return _apply(b, ft)


def _bic_select(F: np.ndarray, y: np.ndarray, base: np.ndarray, names) -> list[int]:
    """Ludvigson-Ng style: pick the subset of macro regressors (plus the CP factor) with the lowest BIC."""
    T = len(y)
    best, sel = np.inf, []
    for r in range(0, F.shape[1] + 1):
        for comb in itertools.combinations(range(F.shape[1]), r):
            Z = np.column_stack([np.ones(T), base] + [F[:, list(comb)]] if comb else [np.ones(T), base])
            e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
            bic = T * np.log(e @ e / T) + Z.shape[1] * np.log(T)
            if bic < best:
                best, sel = bic, list(comb)
    return sel


def macro_design(M: pd.DataFrame) -> pd.DataFrame:
    """Candidate macro regressors: F1..F8 and F1 cubed (Ludvigson & Ng 2009)."""
    D = M.copy()
    D["F1^3"] = M["F1"] ** 3
    return D


def f_ln_macro(inp, t, rows, realtime=True):
    M = inp.macro_at(t, rows.append(pd.DatetimeIndex([t])), realtime)
    if M is None:
        return f_cp(inp, t, rows)
    D = macro_design(M)
    ok = D.loc[rows].notna().all(axis=1).to_numpy()
    rws = rows[ok]
    fr, ft = cp_factor(inp, rws, t)
    rbar = inp.panel.rx.loc[rws, list(inp.maturities)].mean(axis=1).to_numpy()
    Fm = D.loc[rws].to_numpy()
    sel = _bic_select(Fm, rbar, fr, list(D.columns))
    X = np.column_stack([fr, Fm[:, sel]]) if sel else fr[:, None]
    # Guard against extrapolation: today's macro regressors are clipped to the range seen in training.
    # Added after the first run, when the April-May 2020 values (F1 cubed) produced forecasts of -300%.
    xm = np.clip(D.loc[t].to_numpy()[sel], Fm[:, sel].min(axis=0), Fm[:, sel].max(axis=0)) if sel else []
    xt = np.concatenate([[ft], xm])
    b = _ols_multi(X, _targets(inp, rws))
    inp.__dict__.setdefault("_ln_sel", {})[t] = [D.columns[i] for i in sel]
    return _apply(b, xt)


# ----------------------------------------------------------------------------- machine learning

def ml_features(inp: Inputs, t, rows, realtime=True) -> tuple[pd.DataFrame, pd.Series]:
    allr = rows.append(pd.DatetimeIndex([t]))
    F = inp.panel.fwd.loc[allr].mul(100).add_prefix("f")
    F["tau"] = inp.tau.loc[allr]
    M = inp.macro_at(t, allr, realtime)
    if M is not None:
        F = F.join(M)
    return F.iloc[:-1], F.iloc[-1]


class _ML:
    """Refit every ``refit`` months; predict monthly with the latest fit."""

    def __init__(self, kind: str, seed: int, refit: int, realtime: bool = True):
        self.kind, self.seed, self.refit, self.realtime = kind, seed, refit, realtime
        self.model, self.last, self.cols = None, None, None

    def _make(self):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import ElasticNetCV
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.kind == "enet":
            import inspect

            cv = TimeSeriesSplit(n_splits=5, gap=12)
            grid = {"n_alphas": 30} if "n_alphas" in inspect.signature(ElasticNetCV).parameters else {"alphas": 30}
            return MultiOutputRegressor(make_pipeline(StandardScaler(), ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.9], cv=cv, max_iter=20000, **grid)))
        if self.kind == "forest":
            return RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.33,
                                         random_state=self.seed, n_jobs=-1)
        if self.kind == "mlp":
            return _MLPEnsemble(self.seed)
        raise ValueError(self.kind)

    def __call__(self, inp, t, rows):
        X, xt = ml_features(inp, t, rows, self.realtime)
        Y = _targets(inp, rows)
        ok = X.notna().all(axis=1).to_numpy() & np.isfinite(Y).all(axis=1)
        if self.model is None or self.last is None or (t.year * 12 + t.month) - self.last >= self.refit \
                or list(X.columns) != self.cols:
            self.model = self._make()
            self.model.fit(X.to_numpy()[ok], Y[ok])
            self.last, self.cols = t.year * 12 + t.month, list(X.columns)
        x = xt.to_numpy()[None, :]
        if not np.isfinite(x).all():
            x = np.where(np.isfinite(x), x, np.nanmean(X.to_numpy()[ok], 0))
        return self.model.predict(x)[0]


class _MLPEnsemble:
    """Average of 5 small networks with early stopping (in the spirit of Bianchi, Buchner & Tamoni 2021)."""

    def __init__(self, seed: int, n: int = 5):
        self.seed, self.n, self.nets = seed, n, []

    def fit(self, X, Y):
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.ys = Y.std(axis=0)
        self.nets = [make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(16, 8), alpha=1e-2, learning_rate_init=1e-3, max_iter=2000,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
            random_state=self.seed + i)).fit(X, Y / self.ys) for i in range(self.n)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.nets], 0) * self.ys


# ----------------------------------------------------------------------------- engine

def make_models(cfg) -> dict:
    seed, refit = cfg["models"]["seed"], cfg["study"]["refit_ml"]
    lam = cfg["models"]["dl_lambda"]
    return {
        "eh": f_eh,
        "hist_mean": f_hist_mean,
        "fama_bliss": f_fama_bliss,
        "campbell_shiller": f_campbell_shiller,
        "cp": f_cp,
        "pca3": lambda i, t, r: f_pca3(i, t, r, cfg["models"]["pca_k"]),
        "diebold_li": lambda i, t, r: f_diebold_li(i, t, r, lam),
        "acm": lambda i, t, r: f_acm(i, t, r, cfg["models"]["acm_k"]),
        "cycle": f_cycle,
        "ln_macro": f_ln_macro,
        "enet": _ML("enet", seed, refit),
        "forest": _ML("forest", seed, refit),
        "mlp": _ML("mlp", seed, refit),
    }


def make_revised_models(cfg) -> dict:
    """The macro models re-run on today's revised FRED-MD data, to measure the real-time penalty."""
    return {"hist_mean": f_hist_mean,
            "ln_macro_revised": lambda i, t, r: f_ln_macro(i, t, r, realtime=False),
            "enet_revised": _ML("enet", cfg["models"]["seed"], cfg["study"]["refit_ml"], realtime=False)}


def run_oos(inp: Inputs, models: dict, dates: pd.DatetimeIndex, progress: bool = True) -> pd.DataFrame:
    """Long table: date, model, maturity, forecast (decimal log excess return over 12 months)."""
    recs = []
    for k, t in enumerate(dates):
        rows = _train_rows(inp, t)
        fc = {}
        for name, fn in models.items():
            try:
                fc[name] = np.asarray(fn(inp, t, rows), float)
            except Exception as e:  # keep going; a failed month is recorded as missing
                log.warning("%s failed at %s: %s", name, t.date(), e)
                fc[name] = np.full(len(inp.maturities), np.nan)
        members = [fc[m] for m in COMBO_MEMBERS if m in fc]
        if len(members) > 1:
            fc["combo"] = np.nanmean(np.vstack(members), 0)
        for name, v in fc.items():
            for j, n in enumerate(inp.maturities):
                recs.append((t, name, n, v[j]))
        if progress and k % 24 == 0:
            log.info("forecasts %s (%d/%d)", t.date(), k + 1, len(dates))
    return pd.DataFrame(recs, columns=["date", "model", "maturity", "forecast"])
