"""E20 - Level 1: sensitivity errors inside and outside the windows around event instants, and the derivative
branch returned when the clearing instant coincides with a grid point.

* relative l2 errors against central FD over (i) the steps outside +-3h of every event (the protocol of E1),
  (ii) all steps, (iii) only the steps inside the windows
* t_c: forward, backward and central FD at t_c = 0.15 s (clearing instant on a grid point for h = 2 ms and
  1 ms, between grid points for h = 4 ms) against the event-aware sensitivity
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
REL = 1e-6


def stack(tr):
    return np.concatenate([tr.x, tr.y], 1)


def rel(a, b, mask):
    return float(np.linalg.norm((a - b)[mask]) / (np.linalg.norm(b[mask]) + 1e-14))


out = dict(rows=[])
for h in [4e-3, 2e-3, 1e-3]:
    tr = sim.simulate(p, sc, h=h, sens_idx=idx, event_aware=True)
    base = stack(sim.simulate(p, sc, h=h))
    inwin = np.zeros(len(tr.t), bool)
    for e in tr.events:
        inwin |= np.abs(tr.t - e["t"]) <= 3 * h
    outwin = ~inwin
    allm = np.ones(len(tr.t), bool)
    out.setdefault("events", {})[str(h)] = [dict(t=float(e["t"]), name=e["name"],
                                                 on_grid=bool(abs(e["t"] / h - round(e["t"] / h)) < 1e-9)) for e in tr.events]
    for j, (n, i) in enumerate(zip(names, idx)):
        eps = REL * max(abs(p[i]), 1)
        pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
        a = stack(sim.simulate(pp, sc, h=h)); b = stack(sim.simulate(pm, sc, h=h))
        FDc, FDf, FDb = (a - b) / (2 * eps), (a - base) / eps, (base - b) / eps
        VE = np.concatenate([tr.Sx[:, :, j], tr.Sy[:, :, j]], 1)
        r = dict(h=h, param=n, n_in=int(inwin.sum()), n_all=int(len(inwin)),
                 err_out=rel(VE, FDc, outwin), err_all=rel(VE, FDc, allm), err_in=rel(VE, FDc, inwin),
                 err_all_fwd=rel(VE, FDf, allm), err_all_bwd=rel(VE, FDb, allm),
                 err_in_fwd=rel(VE, FDf, inwin), err_in_bwd=rel(VE, FDb, inwin),
                 fwd_vs_bwd=rel(FDf, FDb, allm))
        out["rows"].append(r)
        print({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

# ---- t_c at an event-grid coincidence: which one-sided derivative does the method return?
jt = names.index("t_c"); it = idx[jt]
out["tc_branch"] = []
for h in [2e-3, 1e-3, 4e-3]:
    tr = sim.simulate(p, sc, h=h, sens_idx=idx, event_aware=True)
    base = stack(sim.simulate(p, sc, h=h))
    VE = np.concatenate([tr.Sx[:, :, jt], tr.Sy[:, :, jt]], 1)
    tclear = 0.2 + p[it]
    k_ev = int(round(tclear / h))
    on_grid = abs(tclear / h - k_ev) < 1e-9
    # all steps except the single grid sample at the event instant (algebraic variables jump there)
    m_ex = np.abs(tr.t - tclear) > 0.5 * h
    for eps in [1e-6, 1e-7, 1e-8]:
        pp = p.copy(); pp[it] += eps; pm = p.copy(); pm[it] -= eps
        a = stack(sim.simulate(pp, sc, h=h)); b = stack(sim.simulate(pm, sc, h=h))
        FDf, FDb, FDc = (a - base) / eps, (base - b) / eps, (a - b) / (2 * eps)
        r = dict(h=h, eps=eps, on_grid=bool(on_grid), err_fwd=rel(VE, FDf, m_ex), err_bwd=rel(VE, FDb, m_ex),
                 err_cen=rel(VE, FDc, m_ex), fwd_vs_bwd=rel(FDf, FDb, m_ex),
                 jump_at_event_sample_fwd=float(np.abs((FDf - FDb)[~m_ex]).max()))
        out["tc_branch"].append(r)
        print("tc", {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(out, open("results/e20_event_windows.json", "w"), indent=1)
