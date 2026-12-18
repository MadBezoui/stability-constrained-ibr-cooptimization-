"""E3 - PNNL IEEE 39-bus with IBRs: gradient accuracy, scalability vs FD across penetration levels,
and stability-constrained co-optimisation of GFM dispatch/inertia/damping/Q-droop.

usage: python e3_ieee39.py scal | opt <case> <grad> | base
"""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem, IEEE39_CASES
from varsens.metrics import evaluate
from varsens.opt.trsqp import trsqp, slsqp

what = sys.argv[1]
if what == "scal":
    rows = []
    for case in IEEE39_CASES:
        prob = ieee39_problem(case)
        m, sim = prob.m, prob.sim
        p = prob.p_base
        sel = prob.idx + [m.pidx("kL")]
        for sc in m.scenarios(8.0):
            sim.simulate(p, sc, h=5e-3); sim.simulate(p, sc, h=5e-3, sens_idx=sel)  # compile
            t0 = time.time(); tr0 = sim.simulate(p, sc, h=5e-3); t_sim = time.time() - t0
            t0 = time.time(); tr = sim.simulate(p, sc, h=5e-3, sens_idx=sel); t_sens = time.time() - t0
            w = np.asarray(m.coi_omega(tr0.x, tr0.y, p))
            V = np.asarray(m.bus_vmag(tr0.y))
            r = dict(case=case, scenario=sc.name, ok=bool(tr0.ok), nx=m.nx, ny=m.ny, n_par=len(sel),
                     n_gfm=m.ng, n_gfl=m.nl, t_sim=t_sim, t_sens=t_sens, t_fd_central=2 * len(sel) * t_sim,
                     speedup=2 * len(sel) * t_sim / t_sens, n_events=len(tr.events),
                     f_nadir=float(60 * w.min()), f_max=float(60 * w.max()), v_min=float(V.min()),
                     v_end_min=float(V[-1].min()))
            # gradient accuracy on 3 parameters
            errs = []
            mask = np.ones(len(tr.t), bool)
            for e in tr.events:
                mask &= np.abs(tr.t - e["t"]) > 3 * 5e-3
            for j in range(0, len(sel), max(1, len(sel) // 4)):
                i = sel[j]; eps = 1e-6 * max(abs(p[i]), 1)
                pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
                a = sim.simulate(pp, sc, h=5e-3); b = sim.simulate(pm, sc, h=5e-3)
                if len(a.t) == len(b.t) == len(tr.t):
                    FD = np.concatenate([a.x - b.x, a.y - b.y], 1) / (2 * eps)
                    VE = np.concatenate([tr.Sx[:, :, j], tr.Sy[:, :, j]], 1)
                    errs.append(float(np.linalg.norm((VE - FD)[mask]) / (np.linalg.norm(FD[mask]) + 1e-14)))
            r["fd_rel_err_max"] = max(errs) if errs else None
            rows.append(r); print(r, flush=True)
            if case in ("C0_0pct", "C3_65pct"):
                np.savez(f"results/e3_traj_{case}_{sc.name}.npz", t=tr0.t, w=w, V=V, x=tr0.x)
    json.dump(rows, open("results/e3_scal.json", "w"), indent=1)
elif what == "opt":
    case, grad = sys.argv[2], sys.argv[3]
    prob = ieee39_problem(case, with_fault=False)   # frequency-security co-optimisation (gen-32 trip)
    u0 = prob.p_base[prob.idx].copy()
    t0 = time.time()
    if grad == "slsqp":
        u, hist = slsqp(prob, u0, "ve")
    else:
        u, hist = trsqp(prob, u0, grad, maxit=30)
    J, _, c, _, vals = prob.evaluate(u, None)
    J0, _, c0, _, vals0 = prob.evaluate(u0, None)
    json.dump(dict(case=case, grad=grad, dec=prob.dec, u0=u0.tolist(), u=u.tolist(), J=J, c=c.tolist(),
                   vals=vals, J0=J0, c0=c0.tolist(), vals0=vals0, hist=hist, wall=time.time() - t0,
                   sims=prob.n_sims, cons=[cn.name for cn in prob.cons]),
              open(f"results/e3_opt_{case}_{grad}.json", "w"), indent=1, default=float)
    print("done", J0, "->", J, vals0, vals)
