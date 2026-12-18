"""E9b - C3 bus-16 fault: event-aware sensitivities vs central FD for several perturbation sizes, per parameter."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem
prob = ieee39_problem("C3_65pct"); m, sim, p = prob.m, prob.sim, prob.p_base
sel = prob.idx + [m.pidx("kL")]
sc = m.scenarios(8.0)[0]
h = 5e-3
trA = sim.simulate(p, sc, h=h, sens_idx=sel)
mask = np.ones(len(trA.t), bool)
for e in trA.events:
    mask &= np.abs(trA.t - e["t"]) > 3 * h
names_A = [e["name"] for e in trA.events]
rows = []
for j in range(0, len(sel), max(1, len(sel) // 4)):
    i = sel[j]
    VE = np.concatenate([trA.Sx[:, :, j], trA.Sy[:, :, j]], 1)
    for rel in [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
        eps = rel * max(abs(p[i]), 1)
        pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
        a = sim.simulate(pp, sc, h=h); b = sim.simulate(pm, sc, h=h)
        same = a.ok and b.ok and [e["name"] for e in a.events] == names_A == [e["name"] for e in b.events]
        err = None
        if a.ok and b.ok and len(a.t) == len(b.t) == len(trA.t):
            FD = np.concatenate([a.x - b.x, a.y - b.y], 1) / (2 * eps)
            err = float(np.linalg.norm((VE - FD)[mask]) / (np.linalg.norm(FD[mask]) + 1e-14))
        r = dict(param=m.pnames[i], rel=rel, same_events=bool(same), n_ev=(len(a.events), len(b.events)), err=err)
        rows.append(r); print(r, flush=True)
json.dump(dict(n_events=len(trA.events), rows=rows), open("results/e9b_c3_fd_eps.json", "w"), indent=1)
