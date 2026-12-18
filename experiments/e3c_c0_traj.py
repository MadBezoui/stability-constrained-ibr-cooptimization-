"""E3c - C0 (all synchronous) generator-32 trip trajectory with the AGC-slack model (Level-3 frequency figure),
plus machine-frequency minima and the secondary-control contribution over the 8-s transient."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

out = {}
for case in ["C0_0pct", "C3_65pct"]:
    prob = ieee39_problem(case)
    m, sim, p = prob.m, prob.sim, prob.p_base
    for sc in m.scenarios(8.0):
        tr = sim.simulate(p, sc, h=5e-3)
        w = np.asarray(m.coi_omega(tr.x, tr.y, p))
        V = np.asarray(m.bus_vmag(tr.y))
        agc = np.asarray(tr.x[:, -1])
        r = dict(ok=bool(tr.ok), n_events=len(tr.events), coi_nadir=float(60 * w.min()), t_nadir=float(tr.t[w.argmin()]),
                 f_end=float(60 * w[-1]), agc0=float(agc[0]), agc_change_MW=float(100 * (agc.max() - agc.min())))
        if case == "C0_0pct":
            ws = np.asarray(tr.x[:, [4 * i + 1 for i in range(m.ns)]]) if hasattr(m, "ns") else None
            if ws is not None:
                mins = 60 * ws.min(0); r["machine_min_Hz"] = [float(mins.min()), float(mins.max())]
                r["t_machine_min"] = float(tr.t[ws.min(1).argmin()])
            np.savez(f"results/e3_traj_{case}_{sc.name}.npz", t=tr.t, w=w, V=V, x=tr.x)
        out[f"{case}/{sc.name}"] = r
        print(case, sc.name, r, flush=True)
json.dump(out, open("results/e3c_c0_traj.json", "w"), indent=1)
