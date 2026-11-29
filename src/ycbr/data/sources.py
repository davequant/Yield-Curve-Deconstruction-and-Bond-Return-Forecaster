"""Download and cache every input. All sources are free and need no API key.

- Fed GSW (Gurkaynak, Sack & Wright 2007) Svensson curve, daily since 1961:
  the fitted parameters let us price a zero-coupon bond of any maturity.
- NY Fed ACM (Adrian, Crump & Moench 2013) term premia, the published benchmark
  for our own re-estimation.
- FRED: daily constant-maturity Treasury par yields (H.15), T-bill rates,
  core CPI, Kim-Wright term premium and a few market series.
- FRED-MD (McCracken & Ng 2016): the monthly macro panel, both the latest file
  and every historical vintage since 1999-08, so the macro models can be run
  on the data that was actually available at the time.
- Yahoo Finance: Treasury ETFs (total-return adjusted closes) for a tradable check.

Downloads are cached as gzipped CSV under data/ and never committed.
"""

from __future__ import annotations

import io
import logging
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from ..config import Config

log = logging.getLogger(__name__)
FREDMD_BASE = "https://www.stlouisfed.org"


def _get(url: str, timeout: int = 180, tries: int = 4) -> bytes:
    # Note: FRED's fredgraph endpoint stalls on custom User-Agent strings, so keep the default.
    err = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.content
        except Exception as e:  # pragma: no cover - network
            err = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"download failed: {url}: {err}")


def _path(cfg: Config, name: str) -> Path:
    return cfg.data_dir / name


# ----------------------------------------------------------------------------- GSW

def parse_gsw(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Date,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), index_col=0, parse_dates=True, na_values=["NA"])
    keep = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"] + [c for c in df.columns if c.startswith("SVENY")]
    df = df[keep].dropna(subset=["BETA0"])
    df.index.name = "date"
    return df


def gsw(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    p = _path(cfg, "gsw.csv.gz")
    if refresh or not p.exists():
        log.info("downloading GSW curve")
        parse_gsw(_get(cfg["data"]["gsw_url"])).to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


# ----------------------------------------------------------------------------- ACM

def acm(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    """NY Fed ACM monthly yields, term premia and risk-neutral yields (percent)."""
    p = _path(cfg, "acm_monthly.csv.gz")
    if refresh or not p.exists():
        log.info("downloading ACM term premia")
        raw = _get(cfg["data"]["acm_url"])
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
        m = next(v for k, v in sheets.items() if "onthly" in k)
        m["DATE"] = pd.to_datetime(m["DATE"], format="mixed")
        m = m.set_index("DATE")
        m.index = m.index + pd.offsets.MonthEnd(0)
        m.index.name = "date"
        m.to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


# ----------------------------------------------------------------------------- FRED

def fred_series(cfg: Config, ids: list[str]) -> pd.DataFrame:
    out = []
    for sid in ids:
        raw = _get(f"{cfg['data']['fred_url']}?id={sid}", timeout=90)
        s = pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True, na_values=["."])
        s.columns = [sid]
        out.append(pd.to_numeric(s[sid], errors="coerce"))
    df = pd.concat(out, axis=1).sort_index()
    df.index.name = "date"
    return df


def fred(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    p = _path(cfg, "fred.csv.gz")
    if refresh or not p.exists():
        log.info("downloading FRED series")
        fred_series(cfg, cfg["data"]["fred_cmt"] + cfg["data"]["fred_other"]).to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


# ----------------------------------------------------------------------------- FRED-MD

def _fredmd_links(cfg: Config) -> dict:
    html = _get(cfg["data"]["fredmd_page"]).decode("utf-8", errors="ignore").replace("&amp;", "&")
    hrefs = re.findall(r'href="([^"]*fred-md[^"]*)"', html)
    monthly = sorted({h for h in hrefs if re.search(r"/monthly/\d{4}-(rev-)?\d{2}-md\.csv", h)})
    zips = [h for h in hrefs if h.split("?")[0].endswith(".zip") and "fred-md" in h.split("/")[-1].lower()
            or "historical-vintages-of-fred-md" in h or "historical_fred-md" in h]
    return {"monthly": [FREDMD_BASE + h if h.startswith("/") else h for h in monthly],
            "zips": sorted({FREDMD_BASE + h if h.startswith("/") else h for h in zips
                            if "appendix" not in h and "code" not in h})}


def parse_fredmd(raw: bytes) -> tuple[pd.DataFrame, pd.Series]:
    """A FRED-MD file -> (levels with a month-end index, transformation codes)."""
    df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    first = df.columns[0]
    tc_row = df[df[first].astype(str).str.lower().str.startswith("transform")]
    tcodes = tc_row.iloc[0, 1:].astype(float) if len(tc_row) else df.iloc[0, 1:].astype(float)
    body = df.drop(tc_row.index if len(tc_row) else [0])
    body = body[body[first].notna()]
    idx = pd.to_datetime(body[first], format="mixed", errors="coerce")
    body = body[idx.notna()]
    body.index = idx[idx.notna()] + pd.offsets.MonthEnd(0)
    body = body.drop(columns=[first]).apply(pd.to_numeric, errors="coerce")
    body.index.name = "date"
    return body, tcodes


def fredmd_current(cfg: Config, refresh: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    p, pt = _path(cfg, "fredmd_current.csv.gz"), _path(cfg, "fredmd_tcodes.csv")
    if refresh or not p.exists():
        links = _fredmd_links(cfg)
        url = sorted(links["monthly"], key=lambda u: re.sub(r"rev-", "", u))[-1]
        log.info("downloading FRED-MD %s", url.rsplit("/", 1)[-1])
        df, tc = parse_fredmd(_get(url))
        df.to_csv(p)
        tc.to_csv(pt, header=["tcode"])
    return (pd.read_csv(p, index_col=0, parse_dates=True),
            pd.read_csv(pt, index_col=0)["tcode"])


def vintage_dir(cfg: Config) -> Path:
    d = cfg.data_dir / "fredmd_vintages"
    d.mkdir(exist_ok=True)
    return d


def fredmd_vintages(cfg: Config, refresh: bool = False) -> list[str]:
    """Download every historical FRED-MD vintage (1999-08 onward) as data/fredmd_vintages/YYYY-MM.csv."""
    d = vintage_dir(cfg)
    have = sorted(p.stem for p in d.glob("*.csv"))
    if have and not refresh:
        return have
    links = _fredmd_links(cfg)
    for url in links["zips"]:
        log.info("downloading FRED-MD vintages %s", url.split("/")[-1].split("?")[0])
        with zipfile.ZipFile(io.BytesIO(_get(url, timeout=600))) as z:
            for name in z.namelist():
                m = re.search(r"(\d{4})[-m](\d{2})(?:-md)?\.csv$", name)
                if m and "__MACOSX" not in name:
                    (d / f"{m.group(1)}-{m.group(2)}.csv").write_bytes(z.read(name))
    for url in links["monthly"]:
        m = re.search(r"/(\d{4})-(rev-)?(\d{2})-md\.csv", url)
        key = f"{m.group(1)}-{m.group(3)}"
        if not (d / f"{key}.csv").exists() or m.group(2):
            (d / f"{key}.csv").write_bytes(_get(url))
    return sorted(p.stem for p in d.glob("*.csv"))


def load_vintage(cfg: Config, key: str) -> tuple[pd.DataFrame, pd.Series]:
    return parse_fredmd((vintage_dir(cfg) / f"{key}.csv").read_bytes())


# ----------------------------------------------------------------------------- Yahoo

def etfs(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    p = _path(cfg, "etfs.csv.gz")
    if refresh or not p.exists():
        import yfinance as yf

        log.info("downloading Treasury ETFs")
        cols = {}
        for sym in cfg["data"]["etfs"]:
            for i in range(4):
                raw = yf.download(sym, start="2002-01-01", auto_adjust=True, progress=False, threads=False)
                if len(raw):
                    c = raw["Close"]
                    cols[sym] = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
                    break
                time.sleep(5 * (i + 1))
        close = pd.DataFrame(cols)
        close.index = pd.to_datetime(close.index).tz_localize(None)
        close.index.name = "date"
        close.to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


def download_all(cfg: Config, refresh: bool = True, vintages: bool = True) -> None:
    for name, fn in (("GSW", gsw), ("ACM", acm), ("FRED", fred), ("FRED-MD", fredmd_current), ("ETFs", etfs)):
        try:
            fn(cfg, refresh=refresh)
        except Exception as e:
            log.warning("%s download failed: %s", name, e)
            if name in ("GSW",) and not _path(cfg, "gsw.csv.gz").exists():
                raise
    if vintages:
        fredmd_vintages(cfg, refresh=False)


__all__ = ["gsw", "acm", "fred", "fredmd_current", "fredmd_vintages", "load_vintage", "etfs", "download_all",
           "parse_gsw", "parse_fredmd"]
