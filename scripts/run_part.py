"""Run one slice of the forecast study (used to spread the work over CPU cores). See `ycbr forecast`."""
import logging
import sys
import warnings

from ycbr.config import load_config
from ycbr.forecast import _ML, make_models, make_revised_models, run_oos
from ycbr.pipeline import build_inputs, oos_dates

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
part = sys.argv[1]
cfg = load_config()
inp = build_inputs(cfg)
dates = oos_dates(cfg, inp.panel)
if part == "main":
    ms = make_models(cfg)
elif part == "revised":
    ms = make_revised_models(cfg)
else:  # seeds:1,2
    ms = {"hist_mean": make_models(cfg)["hist_mean"]}
    for sd in part.split(":")[1].split(","):
        ms[f"mlp_seed{sd}"] = _ML("mlp", int(sd), cfg["study"]["refit_ml"])
fc = run_oos(inp, ms, dates)
if part != "main":
    fc = fc[(fc.model != "hist_mean") & (fc.model != "combo")]
fc.to_csv(cfg.data_dir / f"fc_part_{part.replace(':', '_').replace(',', '-')}.csv.gz", index=False)
print("done", part)
