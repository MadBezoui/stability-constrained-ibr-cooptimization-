"""E11 - Replications of the scenario-robust design over independent training sample sets.

usage:  python e11_robust_replications.py <N> <seed>

Trains the scenario program with N samples drawn with ``seed`` (E4 used seed 1000) from the same
multi-start start point, then evaluates the design on the same 1000 test samples as E4 (seed 7).
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem
from varsens.opt.sampled import SampledProblem
from varsens.opt.trsqp import slsqp
from varsens.uncertainty.data import XiSampler

XI = ["Pav", "kL", "kZg", "t_c"]
D = np.load("results/uncertainty_data.npz")
sampler = XiSampler(D["pv_err"], D["load_err"])
N, seed = int(sys.argv[1]), int(sys.argv[2])
tag = f"rob{N}_s{seed}"

xi = sampler.sample(N, seed=seed)
prob = SampledProblem(microgrid_problem, XI, xi)
u0 = np.array(json.load(open("results/e2_multistart.json"))["u"])
t0 = time.time()
u, hist = slsqp(prob, u0, "ve", verbose=False)
wall = time.time() - t0
J_tr, _, c_tr, _, _ = prob.evaluate(u, None)
print(tag, "trained", u, "J", J_tr, "max c", c_tr.max(), "sims", prob.n_sims, "wall", wall, flush=True)

xi_test = sampler.sample(1000, seed=7)
pt = microgrid_problem()
rows = []
t1 = time.time()
for k, x in enumerate(xi_test):
    for n, v in zip(XI, x):
        pt.p_base[pt.m.pidx(n)] = v
    J, _, c, _, vals = pt.evaluate(u, None)
    rows.append(dict(i=k, J=J, c=c.tolist(), rocof=vals["isl_rocof"]))
dyn = np.array([max(r["c"][1:]) for r in rows])
viol = dyn > 1e-6
out = dict(tag=tag, N=N, seed=seed, u=u.tolist(), xi=xi.tolist(), J_train=J_tr, maxc_train=float(c_tr.max()),
           sims=prob.n_sims, wall_train=wall, wall_test=time.time() - t1, n_iter=len(hist),
           viol_rate=float(viol.mean()), k_viol=int(viol.sum()), J_test=float(np.mean([r["J"] for r in rows])),
           rocof_max=float(max(r["rocof"] for r in rows)), rows=rows)
json.dump(out, open(f"results/e11_{tag}.json", "w"), default=float)
print(tag, "tested: viol", out["viol_rate"], "J", out["J_test"], flush=True)
