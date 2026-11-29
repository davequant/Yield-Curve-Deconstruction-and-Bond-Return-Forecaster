import numpy as np
import pandas as pd
import pytest

from ycbr.forecast import Inputs
from ycbr.panel import build_panel


def synthetic_gsw(n_months: int = 360, seed: int = 0) -> pd.DataFrame:
    """Month-end Svensson parameters following persistent AR(1) paths (no network needed)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1975-01-31", periods=n_months, freq="ME")
    b = np.zeros((n_months, 3))
    mu = np.array([6.0, -1.5, -1.0])
    b[0] = mu
    for t in range(1, n_months):
        b[t] = mu + 0.97 * (b[t - 1] - mu) + rng.normal(0, [0.25, 0.3, 0.5])
    df = pd.DataFrame({"BETA0": b[:, 0], "BETA1": b[:, 1], "BETA2": b[:, 2], "BETA3": 0.0,
                       "TAU1": 2.0, "TAU2": -999.99}, index=idx)
    for n in range(1, 31):
        df[f"SVENY{n:02d}"] = 5.0       # only used to mark which maturities exist
    return df


@pytest.fixture(scope="session")
def gsw():
    return synthetic_gsw()


@pytest.fixture(scope="session")
def inputs(gsw):
    p = build_panel(gsw)
    rng = np.random.default_rng(1)
    tau = pd.Series(np.cumsum(rng.normal(0, 0.05, len(p.index))) + 3, index=p.index)
    macro = pd.DataFrame(rng.normal(size=(len(p.index), 8)), index=p.index, columns=[f"F{i}" for i in range(1, 9)])
    return Inputs(panel=p, tau=tau, macro_final=macro, macro_rt={}, start=p.index[0])
