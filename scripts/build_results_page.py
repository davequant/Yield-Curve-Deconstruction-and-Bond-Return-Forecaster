"""Build the static results page: python scripts/build_results_page.py OUT.html [--offline]."""
import sys
from pathlib import Path

from ycbr.config import load_config
from ycbr.webpage import render_page

out = Path(sys.argv[1] if len(sys.argv) > 1 else "web/build/index.html")
out.parent.mkdir(parents=True, exist_ok=True)
cfg = load_config()
out.write_text(render_page(cfg, cfg.root / "web" / "results_page.html", live="--offline" not in sys.argv), encoding="utf-8")
print("wrote", out)
