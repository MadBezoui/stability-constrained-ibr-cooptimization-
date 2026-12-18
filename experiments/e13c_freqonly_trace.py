"""E13c - Level 3 (C3): post-fault load-voltage trace of the frequency-only design (E3b) at h = 5 ms,
appended to results/e13b_initial_h_traces.json."""
import sys, json, numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem
prob = ieee39_problem("C3_65pct")
m = prob.m
u = np.array(json.load(open("results/e3_opt_C3_65pct_slsqp.json"))["u"])
p = prob.p_of(u)
tr = prob.sim.simulate(p, prob.sc["bus16_fault_line_trip"], h=5e-3)
load_buses = np.array(sorted({m.idx[l["bus"]] for l in m.net["loads"]}))
V = np.asarray(m.bus_vmag(tr.y))[:, load_buses].min(1)
d = json.load(open("results/e13b_initial_h_traces.json"))
d["freq_only_5ms"] = dict(t=np.asarray(tr.t).tolist(), V=V.tolist(), ok=bool(tr.ok), n_events=len(tr.events), msg=getattr(tr, "msg", ""))
json.dump(d, open("results/e13b_initial_h_traces.json", "w"))
print("done", tr.ok, len(tr.events), tr.t[-1])
