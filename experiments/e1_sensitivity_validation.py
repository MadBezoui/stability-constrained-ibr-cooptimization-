"""E1 - Sensitivity accuracy on the Level-1 benchmark (GFM on infinite bus, fault + current limiting).

* relative error of event-aware VE vs central FD, per parameter, with and without event terms
* time-step refinement (discrete vs continuous sensitivity consistency)
* figure: trajectories of S_delta for t_c and M, VE vs FD
"""
import json, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
import os; os.makedirs("figures", exist_ok=True)
from varsens.core.hybrid_dae import Simulator
from varsens.models.smib import SMIB

OUT = "results/e1_sensitivity.json"
m = SMIB()
sim = Simulator(m)
p = m.p0.copy()
sc = m.fault_scenario(3.0)
names = ["Pref", "M", "D", "nq", "Xl", "Imax", "t_c"]
idx = [m.pidx(k) for k in names]
res = {"params": names, "rows": []}


def fd_traj(i, h, eps_rel=1e-6):
    eps = eps_rel * max(abs(p[i]), 1)
    pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
    a = sim.simulate(pp, sc, h=h); b = sim.simulate(pm, sc, h=h)
    return np.concatenate([a.x - b.x, a.y - b.y], 1) / (2 * eps)


for h in [4e-3, 2e-3, 1e-3]:
    sim.simulate(p, sc, h=h, sens_idx=idx)
    t0 = time.time(); trA = sim.simulate(p, sc, h=h, sens_idx=idx, event_aware=True); tA = time.time() - t0
    trN = sim.simulate(p, sc, h=h, sens_idx=idx, event_aware=False)
    t0 = time.time(); sim.simulate(p, sc, h=h); t_plain = time.time() - t0
    mask = np.ones(len(trA.t), bool)
    for e in trA.events:
        mask &= np.abs(trA.t - e["t"]) > 3 * h
    for j, (n, i) in enumerate(zip(names, idx)):
        FD = fd_traj(i, h)
        for tag, tr in [("event_aware", trA), ("continuous_only", trN)]:
            VE = np.concatenate([tr.Sx[:, :, j], tr.Sy[:, :, j]], 1)
            Es = np.linalg.norm((VE - FD)[mask]) / (np.linalg.norm(FD[mask]) + 1e-14)
            cos = float(np.sum(VE[mask] * FD[mask]) / (np.linalg.norm(VE[mask]) * np.linalg.norm(FD[mask]) + 1e-30))
            res["rows"].append(dict(h=h, param=n, method=tag, rel_err=float(Es), cos_sim=cos))
    res.setdefault("timing", []).append(dict(h=h, t_sim=t_plain, t_sim_sens=tA, n_params=len(idx),
                                             fd_equiv=2 * len(idx) * t_plain))
    print(f"h={h}: sim {t_plain:.3f}s, sim+{len(idx)} sens {tA:.3f}s, central FD would need {2*len(idx)} sims")
    if h == 2e-3:
        trA2, trN2 = trA, trN
        ev = [(e["t"], e["name"]) for e in trA.events]
        res["events"] = [dict(t=float(t), name=nm) for t, nm in ev]
        res["event_dtau"] = [dict(t=float(e["t"]), name=e["name"], dtau=dict(zip(names, map(float, e["dtau"]))))
                             for e in trA.events]

# event-time sensitivity check: dtau/dp of the current-limit exit vs FD of the located event time
ev_name = "gfm_limit_off"
def ev_time(pp):
    tr = sim.simulate(pp, sc, h=2e-3)
    return [e["t"] for e in tr.events if e["name"] == ev_name][0]
dt_rows = []
k_ev = [k for k, e in enumerate(trA2.events) if e["name"] == ev_name][0]
for j, (n, i) in enumerate(zip(names, idx)):
    eps = 1e-6 * max(abs(p[i]), 1)
    pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
    fd = (ev_time(pp) - ev_time(pm)) / (2 * eps)
    ve = float(trA2.events[k_ev]["dtau"][j])
    dt_rows.append(dict(param=n, dtau_ve=ve, dtau_fd=fd, abs_err=abs(ve - fd)))
res["event_time_sens"] = dt_rows

json.dump(res, open(OUT, "w"), indent=1)
for r in res["rows"]:
    if r["h"] == 2e-3:
        print(f'{r["param"]:5s} {r["method"]:16s} E={r["rel_err"]:.2e} cos={r["cos_sim"]:.6f}')
for r in dt_rows:
    print(f'dtau/d{r["param"]}: VE {r["dtau_ve"]:.6g}  FD {r["dtau_fd"]:.6g}')

# ---------------- figure
fig, ax = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
t = trA2.t
for col, n in enumerate(["t_c", "M"]):
    j = names.index(n); i = idx[j]
    FD = fd_traj(i, 2e-3)
    ax[0, col].plot(t, FD[:, 0], "k-", lw=2.5, alpha=0.35, label="central FD")
    ax[0, col].plot(t, trA2.Sx[:, 0, j], "C0-", lw=1.2, label="event-aware VE")
    ax[0, col].plot(t, trN2.Sx[:, 0, j], "C3--", lw=1.0, label="continuous-only VE")
    ax[0, col].set_title(f"∂δ/∂{n}")
    ax[1, col].semilogy(t, np.abs(trA2.Sx[:, 0, j] - FD[:, 0]) + 1e-16, "C0-", lw=1, label="|VE−FD| event-aware")
    ax[1, col].semilogy(t, np.abs(trN2.Sx[:, 0, j] - FD[:, 0]) + 1e-16, "C3-", lw=1, alpha=0.7, label="|VE−FD| continuous-only")
    for e in trA2.events:
        for a in ax[:, col]:
            a.axvline(e["t"], color="0.6", lw=0.6, ls=":")
    ax[1, col].set_xlabel("time (s)")
ax[0, 0].legend(fontsize=8); ax[1, 0].legend(fontsize=8)
ax[0, 0].set_ylabel("sensitivity"); ax[1, 0].set_ylabel("abs. error")
fig.suptitle("Level 1: GFM on infinite bus, 150 ms terminal fault with current limiting")
fig.tight_layout()
fig.savefig("figures/fig_e1_sensitivity_validation.png", dpi=150)

# state trajectory figure
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
ax[0].plot(t, trA2.x[:, 0]); ax[0].set_title("δ (rad)")
ax[1].plot(t, 50 * trA2.x[:, 1]); ax[1].set_title("f (Hz)")
ii = np.hypot(trA2.y[:, 2], trA2.y[:, 3]); ax[2].plot(t, ii); ax[2].axhline(p[m.pidx("Imax")], color="r", ls="--", lw=0.8)
ax[2].set_title("|i_inv| (pu)")
for a in ax:
    a.set_xlabel("time (s)")
fig.tight_layout(); fig.savefig("figures/fig_e1_trajectories.png", dpi=150)
print("done")
