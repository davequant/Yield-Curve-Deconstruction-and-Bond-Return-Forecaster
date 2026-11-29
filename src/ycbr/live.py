"""Live refresh for the app: today's Treasury curve from FRED, fitted with our Svensson model."""

from __future__ import annotations

import json

from . import data
from .config import Config


def refresh_live(cfg: Config) -> dict:
    data.fred(cfg, refresh=True)
    data.gsw(cfg, refresh=True)
    from .study import latest_curve

    cur = latest_curve(cfg)
    (cfg.data_dir / "latest_curve.json").write_text(json.dumps(cur))
    return cur


def load_latest_curve(cfg: Config) -> dict | None:
    for p in (cfg.data_dir / "latest_curve.json", cfg.reports_dir / "latest_curve.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None
