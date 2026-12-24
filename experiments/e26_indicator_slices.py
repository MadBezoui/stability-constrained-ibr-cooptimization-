"""E26 - Level 2: indicators along one decision through the test points of the gradient check (E2, gradcheck), with the slopes
given there by the event-aware and the continuous-only gradients.

(a) frequency nadir after islanding against virtual inertia M through u3 (FFR reserve larger than the deficit);
(b) RoCoF after islanding against virtual inertia M through u2.
"""
import json, sys
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_DEC
from varsens.metrics import evaluate

prob = microgrid_problem()
prob.cons = [c for c in prob.cons if c.scenario == "unintentional_islanding"]
gc = json.load(open("results/e2_gradcheck.json"))
j = MG_DEC.index("M")
out = {}
for key, row, ind, name, grid in [("nadir", 2, "isl_nadir", "u3", np.linspace(6, 20, 29)),
                                  ("rocof", 1, "isl_rocof", "u2", np.linspace(4, 18, 29))]:
    r = gc["rows"][row]
    u = np.array(r["u"])
    k = r["names"].index(ind) - 1
    cn = [c for c in prob.cons if c.name == ind][0]
    # d(indicator)/dM from the gradient of the scaled constraint
    sgn = -cn.scale if cn.sense == "ge" else cn.scale
    slope = {g: float(sgn * r[g]["gc"][k][j]) for g in ("ve", "ve_naive", "fd")}
    vals, raw = [], []
    for M in np.unique(np.r_[grid, u[j]]):
        v = u.copy(); v[j] = M
        _, _, _, _, va = prob.evaluate(v, None)
        tr = prob.sim.simulate(prob.p_of(v), prob.sc["unintentional_islanding"], h=2e-3)
        f = 50 * tr.x[:, 1]
        vals.append((float(M), float(va[ind])))
        raw.append((float(f.min()), float(np.abs(f[50:] - f[:-50]).max() / 0.1),
                    [(float(e["t"]), e["name"]) for e in tr.events]))
    out[key] = dict(point=name, u=u.tolist(), indicator=ind, M=[a for a, _ in vals], value=[b for _, b in vals],
                    sampled=[(a, b) for a, b, _ in raw], events=[e for _, _, e in raw], M0=float(u[j]), slope=slope)
    print(key, "slopes", slope, "range", min(b for _, b in vals), max(b for _, b in vals), flush=True)
json.dump(out, open("results/e26_indicator_slices.json", "w"), default=float)
