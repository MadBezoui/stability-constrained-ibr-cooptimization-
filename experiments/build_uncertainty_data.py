"""Build the empirical forecast-error pools used by the scenario-based experiments.

Reads the raw RTS-GMLC and Open Power System Data files (``python data/fetch_data.py``) and writes
``results/uncertainty_data.npz`` with

  pv_err      PV forecast errors: real-time (hourly mean of 5-minute values) minus day-ahead output of the RTS-GMLC PV
              plants, normalised by plant capacity, daytime hours only (day-ahead output above 5 % of capacity)
  load_err    relative load forecast errors (actual - forecast) / forecast of the German day-ahead load forecast
  pv_profile  mean normalised real-time PV profile over the plants (for reference)

usage: python experiments/build_uncertainty_data.py [output.npz]
"""
import sys
import numpy as np

sys.path.insert(0, ".")
from varsens.uncertainty.data import pv_forecast_errors, load_forecast_errors

out = sys.argv[1] if len(sys.argv) > 1 else "results/uncertainty_data.npz"
pv_err, pv_profile = pv_forecast_errors()
load_err = load_forecast_errors()
np.savez(out, pv_err=pv_err, load_err=load_err, pv_profile=pv_profile)
print(f"{out}: {pv_err.size} PV plant-hours (mean {pv_err.mean():.4f}, sd {pv_err.std():.4f}), "
      f"{load_err.size} load hours (mean {load_err.mean():.4f}, sd {load_err.std():.4f})")
