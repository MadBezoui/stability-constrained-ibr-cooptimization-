"""E6 - Real-data plausibility check: LBNL distribution PMU Event Library.

From every event we extract the voltage-sag depth (min |V| pu), sag duration below 0.9 pu, and the
RoCoF measured over a 100 ms window from the phase-angle drift.  These empirical envelopes are compared
with the simulated events (voltage dips and RoCoF of the benchmark scenarios).  PMU data contain no
network model, so this is a plausibility check of disturbance signatures, not a parameter validation.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from varsens.paths import DATA
rows = []
for d in sorted(glob.glob(f"{DATA}/pmu_lbnl/Event_Library/*/*")):
    pv = "PV" if "/PV/" in d else "No_PV"
    for f in glob.glob(f"{d}/*_raw_data.csv"):
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if "L1-Mag [Vrms]" not in df.columns:
            continue
        t = (df.iloc[:, 0].values - df.iloc[0, 0]) * 1e-9
        V = df["L1-Mag [Vrms]"].values
        Vn = np.median(V[: max(5, len(V) // 10)])
        v = V / Vn
        ang = np.unwrap(np.deg2rad(df["L1-Ang [Deg]"].values))
        dt = np.median(np.diff(t))
        if not np.isfinite(dt) or dt <= 0:
            continue
        k = max(1, int(round(0.1 / dt)))
        fdev = np.gradient(ang, t) / (2 * np.pi)          # Hz deviation from nominal
        rocof = np.abs(fdev[k:] - fdev[:-k]) / (k * dt) if len(fdev) > k else np.array([np.nan])
        below = v < 0.9
        rows.append(dict(event=os.path.basename(d), pv=pv, pmu=os.path.basename(f).split("_")[0],
                         vmin=float(v.min()), sag_dur=float(below.sum() * dt),
                         rocof_max=float(np.nanmax(rocof)), fdev_max=float(np.nanmax(np.abs(fdev - np.median(fdev)))),
                         fs=float(1 / dt), n=len(v)))
df = pd.DataFrame(rows)
df.to_csv("results/e6_pmu_events.csv", index=False)
summ = dict(
    n_events=int(df.event.nunique()), n_records=len(df),
    vmin_q=df.vmin.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict(),
    sag_dur_q=df[df.sag_dur > 0].sag_dur.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict(),
    frac_below_09=float((df.vmin < 0.9).mean()),
    rocof_q=df.rocof_max.quantile([0.5, 0.9, 0.99]).to_dict(),
)
json.dump(summ, open("results/e6_pmu_summary.json", "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
