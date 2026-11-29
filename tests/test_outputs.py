"""The saved-panel fallback, the ledger scoring and the results-page template."""
from pathlib import Path

import pandas as pd

from ycbr.config import Config, load_config
from ycbr.ledger import score_ledger
from ycbr.pipeline import SavedPanel, save_realised
from ycbr.webpage import PLACEHOLDER

ROOT = Path(__file__).resolve().parents[1]


def test_saved_panel_round_trip(inputs, tmp_path):
    cfg = Config(dict(load_config()), tmp_path)  # write under a temp folder, not reports/
    p = inputs.panel
    save_realised(cfg, p)
    s = SavedPanel(pd.read_csv(cfg.reports_dir / "realised.csv.gz", index_col=0, parse_dates=True))
    pd.testing.assert_frame_equal(s.rx, p.rx, check_names=False, atol=1e-6, check_freq=False)
    pd.testing.assert_frame_equal(s.yields_years([1, 10]), p.yields_years([1, 10]), check_names=False,
                                  atol=1e-6, check_freq=False)


def test_score_ledger_only_fills_known_returns(inputs):
    p = inputs.panel
    t_old, t_new = p.index[-30], p.index[-1]
    led = pd.DataFrame({"forecast_date": [t_old.date().isoformat(), t_new.date().isoformat()],
                        "model": "hist_mean", "maturity": 5, "forecast": 0.01})
    out = score_ledger(led, p)
    assert out.actual.iloc[0] == p.rx.loc[t_old, 5]
    assert pd.isna(out.actual.iloc[1])  # the next year's return is not known yet


def test_template_has_one_placeholder():
    html = (ROOT / "web" / "results_page.html").read_text(encoding="utf-8")
    assert html.count(PLACEHOLDER) == 1
