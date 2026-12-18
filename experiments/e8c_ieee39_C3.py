"""E8c - IEEE-39 C3: initial vs frequency-only optimum (E3b) under both contingencies (Level-3 traces)."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

opt = json.load(open("results/e3_opt_C3_65pct_slsqp.json"))
prob3 = ieee39_problem("C3_65pct", with_fault=True)
m3 = prob3.m
res3 = {}
for tag, u in [("initial", np.array(opt["u0"])), ("optimised", np.array(opt["u"]))]:
    J, _, c, _, vals = prob3.evaluate(u, None)
    pu = prob3.p_of(u)
    tr = prob3.sim.simulate(pu, m3.scenarios(8.0)[1], h=5e-3)
    w = np.asarray(m3.coi_omega(tr.x, tr.y, pu))
    trf = prob3.sim.simulate(pu, m3.scenarios(8.0)[0], h=5e-3)
    V = np.asarray(m3.bus_vmag(trf.y))
    res3[tag] = dict(J=J, c=c.tolist(), vals=vals, t=tr.t.tolist(), f=(60 * w).tolist(),
                     tf=trf.t.tolist(), Vmin_load=V.min(1).tolist(), ok_fault=trf.ok, n_ev_fault=len(trf.events),
                     msg=trf.msg)
    print("C3", tag, "J", J, vals, "fault ok", trf.ok, len(trf.events), trf.msg, flush=True)
json.dump(dict(res3=res3, cons=[cn.name for cn in prob3.cons]), open("results/e8_ieee39_C3.json", "w"))
