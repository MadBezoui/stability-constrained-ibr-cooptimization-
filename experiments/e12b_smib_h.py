"""E12b - Level 1: step-size refinement h = 4, 2, 1, 0.5 ms.

For every h: agreement of the event-aware sensitivities with central FD of the same discretization, the
limit-release instant and its sensitivity, and the GFM angle at t = 1 s and its t_c-sensitivity; the
differences between successive h show the convergence of the discrete quantities to the continuous ones.
"""
import json, sys
import numpy as np

sys.path.insert(0, ".")
from varsens.core.hybrid_dae import Simulator
from varsens.models.smib import SMIB

m = SMIB()
sim = Simulator(m)
p = m.p0.copy()
sc = m.fault_scenario(3.0)
names = ["Pref", "M", "D", "nq", "Xl", "Imax", "t_c"]
idx = [m.pidx(k) for k in names]
rows = []
for h in (4e-3, 2e-3, 1e-3, 5e-4):
    tr = sim.simulate(p, sc, h=h, sens_idx=idx)
    mask = np.ones(len(tr.t), bool)
    for e in tr.events:
        mask &= np.abs(tr.t - e["t"]) > 3 * h
    errs = []
    for j, i in enumerate(idx):
        eps = 1e-6 * max(abs(p[i]), 1)
        pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
        a = sim.simulate(pp, sc, h=h); b = sim.simulate(pm, sc, h=h)
        FD = np.concatenate([a.x - b.x, a.y - b.y], 1) / (2 * eps)
        VE = np.concatenate([tr.Sx[:, :, j], tr.Sy[:, :, j]], 1)
        errs.append(float(np.linalg.norm((VE - FD)[mask]) / (np.linalg.norm(FD[mask]) + 1e-14)))
    rel = [e for e in tr.events if e["name"] == "gfm_limit_off"][0]
    k1 = int(round(1.0 / h))
    rows.append(dict(h=h, max_err=max(errs), errs=dict(zip(names, errs)), t_rel=float(rel["t"]),
                     dtau_rel=dict(zip(names, map(float, rel["dtau"]))), delta_1s=float(tr.x[k1, 0]),
                     ddelta_dtc_1s=float(tr.Sx[k1, 0, names.index("t_c")]), n_events=len(tr.events)))
    print(f"h={h:.0e} maxerr={max(errs):.1e} t_rel={rel['t']:.6f} dtau/dtc={rel['dtau'][6]:.5f} "
          f"delta(1s)={tr.x[k1, 0]:.6f} ddelta/dtc(1s)={tr.Sx[k1, 0, 6]:.5f}", flush=True)
json.dump(rows, open("results/e12b_smib_h.json", "w"), indent=1)
print("E12b done")
