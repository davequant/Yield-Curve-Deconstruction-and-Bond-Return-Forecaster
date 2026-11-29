"""Command line: `ycbr download | forecast | report | ledger | latest | app | all`."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import warnings
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ycbr", description=__doc__)
    ap.add_argument("command", choices=["download", "forecast", "report", "ledger", "latest", "app", "all"])
    ap.add_argument("--config", default=None, help="path to a TOML config (default configs/default.toml)")
    ap.add_argument("--workers", type=int, default=4, help="parallel processes for `forecast`")
    ap.add_argument("--quick", action="store_true", help="skip the extra neural-network seeds")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from .config import load_config

    cfg = load_config(a.config)
    if a.command in ("download", "all"):
        from .data import download_all

        download_all(cfg, refresh=True)
    if a.command in ("forecast", "all"):
        run_forecast(cfg, a.workers, a.quick)
    if a.command in ("report", "all"):
        from .study import run_reports

        run_reports(cfg)
    if a.command in ("ledger", "latest", "all"):
        from .ledger import update_ledger

        rows = update_ledger(cfg)
        print(rows.to_string(index=False))
    if a.command == "app":
        root = Path(__file__).resolve().parents[2]
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(root / "streamlit_app.py")], check=False)


def run_forecast(cfg, workers: int, quick: bool) -> None:
    """Run the four slices of the study in parallel processes, then merge them into reports/forecasts.csv.gz."""
    from .study import merge_parts

    root = Path(__file__).resolve().parents[2]
    for p in cfg.data_dir.glob("fc_part_*.csv.gz"):
        p.unlink()
    parts = ["main", "revised"] + ([] if quick else ["seeds:1,2", "seeds:3,4"])
    script = root / "scripts" / "run_part.py"
    procs, running = list(parts), []
    while procs or running:
        while procs and len(running) < max(1, workers):
            running.append(subprocess.Popen([sys.executable, str(script), procs.pop(0)]))
        running[0].wait()
        if running[0].returncode:
            raise SystemExit(f"forecast slice failed: {running[0].args[-1]}")
        running.pop(0)
    merge_parts(cfg)


if __name__ == "__main__":
    main()
