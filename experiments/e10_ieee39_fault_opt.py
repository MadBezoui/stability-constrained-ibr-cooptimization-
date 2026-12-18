"""E10 - IEEE-39 (C3, 65 % IBR): co-optimisation with BOTH contingencies (gen-32 trip and bus-16 fault),
compared with the frequency-only design of E3b, which turns out not to survive the fault."""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem
from varsens.opt.trsqp import slsqp, trsqp

prob = ieee39_problem("C3_65pct", with_fault=True)
m = prob.m
u0 = prob.p_base[prob.idx].copy()
t0 = time.time()
method = sys.argv[1] if len(sys.argv) > 1 else "trsqp"
# SLSQP's l1 merit has zero weights while all constraints are inactive at u0, so it accepts trial points
# whose fault simulation fails (fixed violation, zero gradient) and stalls there; the trust-region SQP
# rejects such steps and shrinks the radius.
u, hist = (trsqp(prob, u0, "ve", maxit=25) if method == "trsqp" else slsqp(prob, u0, "ve"))
wall = time.time() - t0
J, _, c, _, vals = prob.evaluate(u, None)
pu = prob.p_of(u)
tr = prob.sim.simulate(pu, m.scenarios(8.0)[1], h=5e-3)
w = np.asarray(m.coi_omega(tr.x, tr.y, pu))
trf = prob.sim.simulate(pu, m.scenarios(8.0)[0], h=5e-3)
V = np.asarray(m.bus_vmag(trf.y))
json.dump(dict(case="C3_65pct", method=method, dec=prob.dec, u0=u0.tolist(), u=u.tolist(), J=J, c=c.tolist(), vals=vals,
               cons=[cn.name for cn in prob.cons], hist=hist, wall=wall, sims=prob.n_sims,
               t=tr.t.tolist(), f=(60 * w).tolist(), tf=trf.t.tolist(), Vmin_load=V.min(1).tolist(),
               ok_fault=trf.ok, n_ev_fault=len(trf.events)),
          open("results/e10_ieee39_fault_opt.json", "w"), default=float)
print("E10 done", J, vals, "sims", prob.n_sims, "wall", wall)
