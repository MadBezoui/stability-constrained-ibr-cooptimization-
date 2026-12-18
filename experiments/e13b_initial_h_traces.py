"""E13b - Level 3 (C3): post-fault load-voltage traces of the initial design for h = 5, 2.5 and 1.25 ms
(event cap raised to 20000), written to results/e13b_initial_h_traces.json."""
import sys, json, numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem
prob = ieee39_problem("C3_65pct")
m, sim = prob.m, prob.sim
sc = prob.sc["bus16_fault_line_trip"]
u0 = prob.p_base[prob.idx].copy()
p = prob.p_of(u0)
load_buses = np.array(sorted({m.idx[l["bus"]] for l in m.net["loads"]}))
out = {}
for h in (5e-3, 2.5e-3, 1.25e-3):
    tr = sim.simulate(p, sc, h=h, max_events=20000)
    t = np.asarray(tr.t)
    lim = np.array([[md[3 + k] for k in range(m.ng)] for md in tr.modes])
    act = np.where(lim.any(1))[0]
    V = np.asarray(m.bus_vmag(tr.y))[:, load_buses].min(1)
    after = t >= 1.1
    print(h, "ok", tr.ok, getattr(tr, "msg", ""), "events", len(tr.events), "last limit", t[act[-1]] if len(act) else None,
          "vmin after 1.1 s", V[after].min() if after.any() else None, "V at 1.1", V[np.searchsorted(t, 1.1)], "V at 2.0", V[np.searchsorted(t, 2.0)], flush=True)
    out[str(h)] = dict(t=t.tolist(), V=V.tolist(), ok=bool(tr.ok), n_events=len(tr.events),
                       t_last_limit=float(t[act[-1]]) if len(act) else None)
json.dump(out, open("results/e13b_initial_h_traces.json", "w"))
