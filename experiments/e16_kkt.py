"""E16 - First-order optimality (KKT) residuals of the reported designs and consistency of the initial mode.

At each design u, with the event-aware gradients in scaled variables z in [0, 1]:
  active set  A = {i : c_i >= -tol} plus the active bounds,
  multipliers lambda >= 0 from min || grad J + A^T lambda ||  (NNLS),
  stationarity residual r = || grad J + A^T lambda ||_inf / max(|| grad J ||_inf, 1)
and the largest constraint violation. The switching functions at the pre-disturbance equilibrium are also
evaluated to check that the initial mode (all limits released, no FFR) is consistent.
"""
import json, sys
import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, ieee39_problem
from varsens.opt.sampled import SampledProblem
from varsens.uncertainty.data import XiSampler


def kkt(prob, u, tol=1e-4, btol=1e-6):
    sc = prob.ub - prob.lb
    z = (u - prob.lb) / sc
    J, gJ, c, gc, vals = prob.evaluate(u, "ve")
    gJ, gc = gJ * sc, gc * sc
    rows, names = [], []
    for i, ci in enumerate(c):
        if ci >= -tol:
            rows.append(gc[i]); names.append(f"c{i}")
    for j in range(len(z)):
        if z[j] <= btol:
            e = np.zeros(len(z)); e[j] = -1.0; rows.append(e); names.append(f"lb{j}")
        elif z[j] >= 1 - btol:
            e = np.zeros(len(z)); e[j] = 1.0; rows.append(e); names.append(f"ub{j}")
    A = np.array(rows).reshape(-1, len(z))
    if len(A):
        lam, _ = nnls(A.T, -gJ)
        r = gJ + A.T @ lam
    else:
        lam, r = np.zeros(0), gJ
    return dict(J=J, maxviol=float(max(c.max(), 0.0)), res=float(np.max(np.abs(r)) / max(np.max(np.abs(gJ)), 1.0)),
                res_abs=float(np.max(np.abs(r))), gJ_inf=float(np.max(np.abs(gJ))), active=names,
                lam=lam.tolist(), c=c.tolist())


def mode0_check(prob, u):
    p = prob.p_of(u)
    sim = prob.sim
    m = sim.m
    out = {}
    for sc in prob.sc.values():
        mode = tuple(sc.mode0 if sc.mode0 is not None else m.mode0)
        x0, y0, _, _ = sim.equilibrium(p, mode)
        s = np.asarray(sim._fns(mode)["svals"](x0, y0, p))
        ok = all((s[i] <= 0) == (mode[sf.bit] == 0) for i, sf in enumerate(m.surfaces))
        out[sc.name] = dict(consistent=bool(ok), s_max=float(np.max(s)))
    return out


res = {}
mg = microgrid_problem()
for name, f in (("local", "results/e2_slsqp.json"), ("multistart", "results/e2_multistart.json")):
    u = np.array(json.load(open(f))["u"])
    res[name] = kkt(mg, u); res[name]["mode0"] = mode0_check(mg, u)
    print(name, {k: v for k, v in res[name].items() if k not in ("lam", "c")}, flush=True)

D = np.load("results/uncertainty_data.npz")
sampler = XiSampler(D["pv_err"], D["load_err"])
tr12 = json.load(open("results/e4_train_rob12.json"))
sp = SampledProblem(microgrid_problem, ["Pav", "kL", "kZg", "t_c"], np.array(tr12["xi"]))
u = np.array(tr12["u"])
res["rob12"] = kkt(sp, u)
print("rob12", {k: v for k, v in res["rob12"].items() if k not in ("lam", "c")}, flush=True)
json.dump(res, open("results/e16_kkt.json", "w"), indent=1, default=float)

pf = ieee39_problem("C3_65pct", with_fault=False)
u = np.array(json.load(open("results/e3_opt_C3_65pct_slsqp.json"))["u"])
res["ieee_freq_only"] = kkt(pf, u); res["ieee_freq_only"]["mode0"] = mode0_check(pf, u)
print("ieee_freq_only", {k: v for k, v in res["ieee_freq_only"].items() if k not in ("lam", "c")}, flush=True)
json.dump(res, open("results/e16_kkt.json", "w"), indent=1, default=float)
pj = ieee39_problem("C3_65pct", with_fault=True)
u = np.array(json.load(open("results/e10_ieee39_fault_opt.json"))["u"])
res["ieee_joint"] = kkt(pj, u); res["ieee_joint"]["mode0"] = mode0_check(pj, u)
print("ieee_joint", {k: v for k, v in res["ieee_joint"].items() if k not in ("lam", "c")}, flush=True)
u0 = pj.p_base[pj.idx].copy()
res["ieee_initial_mode0"] = mode0_check(pj, u0)
print("ieee initial mode0", res["ieee_initial_mode0"])
json.dump(res, open("results/e16_kkt.json", "w"), indent=1, default=float)
print("E16 done")
