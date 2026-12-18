"""E12 - Level 2: sensitivity of the designs to the step size h and to the smoothing parameter kappa.

usage: python e12_mg_h_kappa.py A | B

Part A: the local, multi-start and N=12 scenario designs (all optimized at h = 2 ms, kappa x1) are
        re-evaluated at h = 2, 1, 0.5 ms with kappa x0.5, x1, x2 and without smoothing (exact max/min of the
        sampled trajectory, kscale = 1e9). Each trajectory is simulated once per h and design.
Part B: SLSQP with event-aware gradients is re-run at (h, kappa) = (1 ms, x1), (2 ms, x2), (1 ms, x2)
        from u0 and from the multi-start start that reached the best design.
"""
import json, sys, time
import numpy as np
from scipy.stats import qmc

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_U0, MG_LB, MG_UB
from varsens.metrics import evaluate
from varsens.opt.trsqp import slsqp

part = sys.argv[1]
base = microgrid_problem()
sim = base.sim
designs = {"local": json.load(open("results/e2_slsqp.json"))["u"],
           "multistart": json.load(open("results/e2_multistart.json"))["u"],
           "rob12": json.load(open("results/e4_train_rob12.json"))["u"]}
KS = (0.5, 1.0, 2.0, 1e9)
if part == "A":
    out = []
    for h in (2e-3, 1e-3, 5e-4):
        probs = {ks: microgrid_problem(h=h, kscale=ks, sim=sim) for ks in KS}
        p0 = probs[1.0]
        for name, u in designs.items():
            p = p0.p_of(np.array(u))
            x0, y0, _, _ = sim.equilibrium(p)
            trs, nev = {}, {}
            for sname, sc in p0.sc.items():
                tr = sim.simulate(p, sc, h=h, init=(x0, y0, None, None))
                trs[sname] = tr; nev[sname] = [e["name"] for e in tr.events]
            for ks, pr in probs.items():
                vals = {}
                for sname, tr in trs.items():
                    mets = {c.name: c.metric for c in pr.cons if c.scenario == sname}
                    v, _ = evaluate(mets, tr, p)
                    vals.update(v)
                c = []
                for cn in pr.cons:
                    v = vals[cn.name]
                    c.append((cn.limit - v) / cn.scale if cn.sense == "ge" else (v - cn.limit) / cn.scale)
                out.append(dict(design=name, h=h, kscale=ks, c=c, maxc=float(max(c)), vals=vals,
                                n_events={k: len(v) for k, v in nev.items()}, events=nev))
                print("A", name, h, ks, f"maxc={max(c):.3e}", {k: round(v, 4) for k, v in vals.items()}, flush=True)
            json.dump(out, open("results/e12_mg_h_kappa_A.json", "w"), indent=1, default=float)
else:
    out = []
    starts = {"u0": np.array(MG_U0),
              "ms_start": (np.array(MG_LB) + (np.array(MG_UB) - np.array(MG_LB)) * qmc.Sobol(6, seed=3).random(4))[1]}
    for h, ks in ((1e-3, 1.0), (2e-3, 2.0), (1e-3, 2.0)):
        for sname, s in starts.items():
            prob = microgrid_problem(h=h, kscale=ks, sim=sim)
            t0 = time.time()
            u, hist = slsqp(prob, s, "ve", verbose=False)
            J, _, c, _, vals = prob.evaluate(u, None)
            J0, _, c0, _, _ = base.evaluate(u, None)      # the new design on the nominal discretization
            out.append(dict(start=sname, h=h, kscale=ks, u=u.tolist(), J=J, maxc=float(c.max()),
                            sims=prob.n_sims, wall=time.time() - t0, J_nom=J0, maxc_nom=float(c0.max())))
            print("B", sname, h, ks, f"J={J:.5f} maxc={c.max():.2e} sims={prob.n_sims}", np.round(u, 3), flush=True)
            json.dump(out, open("results/e12_mg_h_kappa_B.json", "w"), indent=1, default=float)
print("E12", part, "done")
