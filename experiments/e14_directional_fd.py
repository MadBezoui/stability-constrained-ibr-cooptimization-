"""E14 - Directional-derivative test of the Level-2 gradients over a range of perturbations.

For three design points (u0 without FFR, a test point with FFR, the multi-start optimum) and three random
unit directions d in the scaled decision space (z = (u - lb)/(ub - lb)), compares the event-aware directional derivative
grad(Phi) . d of the objective and the eight constraints with forward and central differences for
eps = 1e-2 ... 1e-9, and records whether the event sequence of any contingency changes at u +- eps d.
"""
import json, sys
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_U0

prob = microgrid_problem()
sim = prob.sim
_orig = sim.simulate
last = []


def rec_sim(*a, **k):
    tr = _orig(*a, **k)
    last.append(tuple(e["name"] for e in tr.events))
    return tr


sim.simulate = rec_sim
lb, ub = prob.lb, prob.ub
sc = ub - lb


def F(z, grad=None):
    last.clear()
    J, gJ, c, gc, _ = prob.evaluate(lb + sc * z, grad)
    v = np.r_[J, c]
    g = None if gJ is None else np.vstack([gJ, gc]) * sc     # d/dz
    return v, g, tuple(last)


pts = {"u0 (no FFR)": np.array(MG_U0),
       "test point with FFR": np.array([-0.4, 0.9, 10.0, 60.0, 0.1, 0.3]),
       "multi-start optimum": np.array(json.load(open("results/e2_multistart.json"))["u"])}
rng = np.random.default_rng(11)
eps_list = 10.0 ** -np.arange(2, 10)
out = []
for name, u in pts.items():
    z = (u - lb) / sc
    v0, G, ev0 = F(z, "ve")
    for kd in range(3):
        d = rng.normal(size=len(z)); d /= np.linalg.norm(d)
        dd = G @ d
        rows = []
        for eps in eps_list:
            # unclipped: the model is defined slightly outside the box (eps <= 1e-2 keeps M, D > 0)
            zp = z + eps * d; zm = z - eps * d
            vp, _, evp = F(zp)
            vm, _, evm = F(zm)
            fwd = (vp - v0) / eps
            cen = (vp - vm) / (2 * eps)
            nrm = max(np.max(np.abs(dd)), 1e-12)
            rows.append(dict(eps=eps, fwd_err=float(np.max(np.abs(fwd - dd)) / nrm),
                             cen_err=float(np.max(np.abs(cen - dd)) / nrm),
                             ev_change=bool(evp != ev0 or evm != ev0)))
            print(name, kd, f"eps={eps:.0e} fwd={rows[-1]['fwd_err']:.2e} cen={rows[-1]['cen_err']:.2e} "
                  f"evchg={rows[-1]['ev_change']}", flush=True)
        out.append(dict(point=name, u=u.tolist(), dir=d.tolist(), dd=dd.tolist(), rows=rows,
                        n_events=[len(e) for e in ev0]))
json.dump(out, open("results/e14_directional_fd.json", "w"), indent=1)
print("E14 done")
