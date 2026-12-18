"""Empirical uncertainty models built from public data.

* PV forecast error  : RTS-GMLC day-ahead vs real-time (5-min averaged to hourly) PV, normalised by
                       plant capacity, daytime hours only.
* Load forecast error: Open Power System Data (ENTSO-E transparency) day-ahead load forecast vs actual,
                       relative error  (P_actual - P_forecast) / P_forecast.
* Grid strength      : log-normal short-circuit-ratio variation (no public bus-level data; assumption).
* Clearing time      : uniform over protection settings [0.10, 0.20] s (assumption, IEEE 1547 / grid codes).
"""
import numpy as np
import pandas as pd

from ..paths import DATA


def pv_forecast_errors(data=DATA):
    d = f"{data}/rtsgmlc/RTS_Data"
    da = pd.read_csv(f"{d}/timeseries_data_files/PV/DAY_AHEAD_pv.csv")
    rt = pd.read_csv(f"{d}/timeseries_data_files/PV/REAL_TIME_pv.csv")
    gen = pd.read_csv(f"{d}/SourceData/gen.csv")
    cap = gen.set_index("GEN UID")["PMax MW"]
    cols = [c for c in da.columns if c not in ("Year", "Month", "Day", "Period")]
    rt["Hour"] = (rt["Period"] - 1) // 12 + 1
    rth = rt.groupby(["Year", "Month", "Day", "Hour"])[cols].mean().reset_index()
    rth = rth.rename(columns={"Hour": "Period"})
    mg = da.merge(rth, on=["Year", "Month", "Day", "Period"], suffixes=("_da", "_rt"))
    errs, prof = [], []
    for c in cols:
        C = cap.get(c, np.nan)
        if not np.isfinite(C) or C <= 0:
            continue
        a, b = mg[c + "_da"].values / C, mg[c + "_rt"].values / C
        day = a > 0.05
        errs.append(b[day] - a[day])
        prof.append(b)
    return np.concatenate(errs), np.mean(prof, 0)


def load_forecast_errors(data=DATA, country="DE"):
    f = f"{data}/opsd/time_series_60min_singleindex.csv"
    use = ["utc_timestamp", f"{country}_load_actual_entsoe_transparency", f"{country}_load_forecast_entsoe_transparency"]
    df = pd.read_csv(f, usecols=use).dropna()
    a, fc = df[use[1]].values, df[use[2]].values
    ok = fc > 0
    return (a[ok] - fc[ok]) / fc[ok]


class XiSampler:
    """Joint sampler for ξ = [P_av, k_L, k_Zg, t_c] around a forecast operating point."""

    def __init__(self, pv_err, load_err, Pav_fc=0.6, pv_rating=0.7, sigma_lnZ=0.25, tc=(0.10, 0.20)):
        self.pv_err, self.load_err = pv_err, load_err
        self.Pav_fc, self.rating = Pav_fc, pv_rating
        self.sigma_lnZ, self.tc = sigma_lnZ, tc

    def sample(self, n, seed):
        r = np.random.default_rng(seed)
        e_pv = r.choice(self.pv_err, n)
        e_l = r.choice(self.load_err, n)
        Pav = np.clip(self.Pav_fc + e_pv * self.rating, 0.0, self.rating)
        kL = 1.0 + e_l
        kZ = np.exp(r.normal(0.0, self.sigma_lnZ, n))
        tc = r.uniform(*self.tc, n)
        return np.c_[Pav, kL, kZ, tc]
