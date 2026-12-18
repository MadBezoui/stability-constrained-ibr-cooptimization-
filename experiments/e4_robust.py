"""E4 - Uncertainty-aware optimisation and out-of-sample validation.

usage:
  python e4_robust.py train det        # nominal-forecast optimisation
  python e4_robust.py train rob <N>    # scenario-robust optimisation with N training samples
  python e4_robust.py test <tag> <i0> <i1>   # out-of-sample evaluation chunk
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_U0
from varsens.opt.sampled import SampledProblem
from varsens.opt.trsqp import trsqp, slsqp
from varsens.uncertainty.data import XiSampler

XI = ["Pav", "kL", "kZg", "t_c"]
D = np.load("results/uncertainty_data.npz")
sampler = XiSampler(D["pv_err"], D["load_err"])
mode = sys.argv[1]

if mode == "train":
    tag = sys.argv[2]
    if tag == "det":
        xi = np.array([[0.6, 1.0, 1.0, 0.15]])
    else:
        N = int(sys.argv[3]); tag = f"rob{N}"
        xi = sampler.sample(N, seed=1000)
    prob = SampledProblem(microgrid_problem, XI, xi)
    # warm start from the deterministic solution when available
    # start from the best multi-start deterministic solution (the problem is non-convex)
    try:
        u0 = np.array(json.load(open("results/e2_multistart.json"))["u"])
    except FileNotFoundError:
        u0 = np.array(MG_U0)
    t0 = time.time()
    u, hist = slsqp(prob, u0, "ve")
    json.dump(dict(tag=tag, u=u.tolist(), xi=xi.tolist(), hist=hist, wall=time.time() - t0,
                   sims=prob.n_sims), open(f"results/e4_train_{tag}.json", "w"), indent=1, default=float)
    print(tag, "done", u)
else:
    tag, i0, i1 = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    u = np.array(json.load(open(f"results/e4_train_{tag}.json"))["u"])
    xi_test = sampler.sample(1000, seed=7)[i0:i1]
    prob = microgrid_problem()
    rows = []
    for k, xi in enumerate(xi_test):
        for n, v in zip(XI, xi):
            prob.p_base[prob.m.pidx(n)] = v
        J, _, c, _, vals = prob.evaluate(u, None)
        rows.append(dict(i=i0 + k, xi=xi.tolist(), J=J, c=c.tolist(), vals=vals))
    json.dump(dict(tag=tag, cons=[c.name for c in prob.cons], rows=rows),
              open(f"results/e4_test_{tag}_{i0}.json", "w"), default=float)
    print("test chunk done", tag, i0, i1)
