"""E2 - Deterministic stability-constrained co-optimisation of the Level-2 microgrid.

usage: python e2_microgrid_optimisation.py <method>
methods:
  ve | fd | ve_naive            trust-region SQP with event-aware, finite-difference or continuous-only gradients
  slsqp | cobyla | de           SLSQP (event-aware gradients), COBYLA, differential evolution
  multistart | ms_naive | ms_fd five-start SLSQP / trust-region SQP with event-aware gradients; SLSQP with
                                continuous-only gradients from five starts; SLSQP with finite differences from one start
  gradcheck                     gradient check at three test points (event-aware, continuous-only, finite differences)
  economic | sequential         ablations: dispatch without dynamic constraints; dispatch first, then controllers only
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_U0, MG_DEC, MG_LB, MG_UB
from varsens.opt.trsqp import trsqp, cobyla, de, slsqp

meth = sys.argv[1]
prob = microgrid_problem()
u0 = np.array(MG_U0, float)
out = dict(method=meth, decisions=MG_DEC, u0=u0.tolist())
t0 = time.time()

if meth in ("ve", "fd", "ve_naive"):
    u, hist = trsqp(prob, u0, meth, maxit=40)
    out.update(u=u.tolist(), hist=hist)
elif meth == "multistart":
    # multi-start gradient-based search (problem is non-convex: FFR vs inertia trade-off)
    from scipy.stats import qmc
    starts = [u0] + list(np.array(MG_LB) + (np.array(MG_UB) - np.array(MG_LB)) * qmc.Sobol(6, seed=3).random(4))
    best, runs = None, []
    for k, s in enumerate(starts):
        for alg in ("slsqp", "trsqp"):
            n0 = prob.n_sims
            uu, hh = (slsqp(prob, s, "ve") if alg == "slsqp" else trsqp(prob, s, "ve", maxit=40))
            J, _, c, _, _ = prob.evaluate(uu, None)
            runs.append(dict(start=list(s), alg=alg, u=uu.tolist(), J=J, viol=float(max(c.max(), 0)),
                             sims=prob.n_sims - n0, iters=len(hh)))
            print(runs[-1], flush=True)
            if c.max() <= 1e-4 and (best is None or J < best[1]):
                best = (uu, J)
    out.update(u=best[0].tolist(), runs=runs)
elif meth in ("ms_naive", "ms_fd"):
    # same multi-start points, SLSQP driven by continuous-only VE or by finite differences
    from scipy.stats import qmc
    g = "ve_naive" if meth == "ms_naive" else "fd"
    starts = [u0] + list(np.array(MG_LB) + (np.array(MG_UB) - np.array(MG_LB)) * qmc.Sobol(6, seed=3).random(4))
    if meth == "ms_fd":
        starts = starts[2:3]   # the start from which VE-SLSQP reached the best optimum
    best, runs = None, []
    for s in starts:
        n0 = prob.n_sims
        uu, hh = slsqp(prob, s, g)
        J, _, c, _, _ = prob.evaluate(uu, None)
        runs.append(dict(start=list(s), alg="slsqp-" + g, u=uu.tolist(), J=J, viol=float(max(c.max(), 0)),
                         sims=prob.n_sims - n0, iters=len(hh)))
        print(runs[-1], flush=True)
        if c.max() <= 1e-4 and (best is None or J < best[1]):
            best = (uu, J)
    out.update(u=(best[0] if best else uu).tolist(), runs=runs)
elif meth == "slsqp":
    u, hist = slsqp(prob, u0, "ve")
    out.update(u=u.tolist(), hist=hist)
elif meth == "cobyla":
    u, hist = cobyla(prob, u0, maxfun=250)
    out.update(u=u.tolist(), hist=hist)
elif meth == "de":
    u, hist = de(prob, maxevals=360, seed=1)
    out.update(u=u.tolist(), hist=hist)
elif meth == "economic":
    # ablation 1: dispatch and controls chosen without dynamic constraints (only static headroom)
    from scipy.optimize import minimize
    def f(z):
        J, _, c, _, _ = prob.evaluate(np.asarray(z), None)
        return J
    lb, ub = prob.lb, prob.ub
    best = None
    # the static problem is cheap: cost is monotone in each variable -> pick bounds that minimise C_op
    u = u0.copy(); u[0] = -0.8; u[1] = 1.0; u[2] = lb[2]; u[3] = lb[3]; u[5] = 0.0
    J, _, c, _, vals = prob.evaluate(u, None)
    out.update(u=u.tolist(), J=J, c=c.tolist(), vals=vals)
elif meth == "sequential":
    # ablation 5: economic dispatch first (Pref=-0.8, alpha=1), then tune controllers only
    from varsens.opt.problem import StabilityProblem
    u_disp = u0.copy(); u_disp[0] = -0.8; u_disp[1] = 1.0
    sub = microgrid_problem()
    keep = [2, 3, 4, 5]
    sub.dec = [MG_DEC[i] for i in keep]
    sub.idx = [sub.m.pidx(n) for n in sub.dec]
    sub.lb, sub.ub = np.array(MG_LB)[keep], np.array(MG_UB)[keep]
    sub.p_base = sub.p_of(u_disp) if False else sub.p_base
    pb = sub.p_base.copy(); pb[sub.m.pidx("Pref")] = -0.8; pb[sub.m.pidx("alpha")] = 1.0
    sub.p_base = pb
    uc, hist = trsqp(sub, u0[keep], "ve", maxit=40)
    u = u_disp.copy(); u[keep] = uc
    out.update(u=u.tolist(), hist=hist)
elif meth == "gradcheck":
    rows = []
    for k, uu in enumerate([u0, np.array([-0.4, 0.9, 10.0, 60.0, 0.1, 0.3]), np.array([0.0, 0.7, 15.0, 30.0, 0.12, 0.5])]):
        res = {}
        for g in ("ve", "ve_naive", "fd"):
            ts = time.time()
            J, gJ, c, gc, vals = prob.evaluate(uu, g)
            res[g] = dict(gJ=gJ.tolist(), gc=gc.tolist(), time=time.time() - ts)
        for g in ("ve", "ve_naive"):
            G = np.vstack([res[g]["gJ"], res[g]["gc"]]); F = np.vstack([res["fd"]["gJ"], res["fd"]["gc"]])
            per = [float(np.linalg.norm(G[r] - F[r]) / (np.linalg.norm(F[r]) + 1e-12)) for r in range(len(F))]
            res[g]["rel_err_rows"] = per
            res[g]["cos_rows"] = [float(G[r] @ F[r] / (np.linalg.norm(G[r]) * np.linalg.norm(F[r]) + 1e-30)) for r in range(len(F))]
        rows.append(dict(u=uu.tolist(), names=["J"] + [c.name for c in prob.cons], **res))
    out.update(rows=rows)

out["wall"] = time.time() - t0
out["sims"] = prob.n_sims
if "u" in out and meth not in ("economic",):
    J, _, c, _, vals = prob.evaluate(np.array(out["u"]), None)
    out.update(J=J, c=c.tolist(), vals=vals, cons=[cn.name for cn in prob.cons])
json.dump(out, open(f"results/e2_{meth}.json", "w"), indent=1, default=float)
print(meth, "done", out.get("J"), out["wall"])
