"""E8b - add the GFM active power to the Level-2 islanding traces."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import microgrid_problem

prob = microgrid_problem(); mg = prob.m
tr = json.load(open("results/e8_microgrid_traces.json"))
for dn in ["initial", "local", "multistart", "robust12"]:
    u = np.array(tr[f"{dn}|metrics"]["u"])
    pu = prob.p_of(u)
    for s in mg.scenarios(3.0):
        t = prob.sim.simulate(pu, s, h=2e-3)
        P = t.y[:, 2] * t.y[:, 6] + t.y[:, 3] * t.y[:, 7]
        tr[f"{dn}|{s.name}"]["P"] = P.tolist()
    print(dn, "P0", P[0], flush=True)
json.dump(tr, open("results/e8_microgrid_traces.json", "w"))
