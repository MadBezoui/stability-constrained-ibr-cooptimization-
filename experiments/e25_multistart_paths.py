"""E25 - Level 2: iterates of the five SLSQP starts with event-aware (ve) and continuous-only (ve_naive) gradients.

usage: python experiments/e25_multistart_paths.py ve | ve_naive
"""
import json, sys, time
import numpy as np
from scipy.stats import qmc

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_U0, MG_LB, MG_UB
from varsens.opt.trsqp import slsqp

g = sys.argv[1]
prob = microgrid_problem()
u0 = np.array(MG_U0, float)
starts = [u0] + list(np.array(MG_LB) + (np.array(MG_UB) - np.array(MG_LB)) * qmc.Sobol(6, seed=3).random(4))
runs = []
for s in starts:
    n0 = prob.n_sims; t0 = time.time()
    u, hist = slsqp(prob, s, g, verbose=False)
    J, _, c, _, _ = prob.evaluate(u, None)
    runs.append(dict(start=list(s), u=u.tolist(), J=float(J), viol=float(max(c.max(), 0)), sims=prob.n_sims - n0,
                     hist=hist, wall=time.time() - t0))
    print(g, "J", round(J, 5), "viol", runs[-1]["viol"], "sims", runs[-1]["sims"], f"{runs[-1]['wall']:.0f} s", flush=True)
    json.dump(dict(grad=g, runs=runs), open(f"results/e25_paths_{g}.json", "w"), default=float)
