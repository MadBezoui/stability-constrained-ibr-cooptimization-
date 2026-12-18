"""E23b - Level 3 (C3): simulations along the cost-descent direction from the final iterate of the stalled run.
The four GFM set-points P are raised by s of their ranges (the objective decreases with P); the bus-16 fault is simulated at h = 5 ms."""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem
prob = ieee39_problem("C3_65pct")
sc = prob.sc["bus16_fault_line_trip"]
lb, ub = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
u = np.array(json.load(open("results/e15_penalty_5.json"))["u"])
iP = [k for k, n in enumerate(prob.dec) if n.startswith("P_")]
out = []
for s in [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]:
    uu = u.copy(); uu[iP] += s * (ub - lb)[iP]
    t0 = time.time()
    tr = prob.sim.simulate(prob.p_of(uu), sc, h=5e-3)
    ts = [float(e["t"]) for e in tr.events]
    r = dict(s=s, ok=bool(tr.ok), events=len(tr.events), msg=getattr(tr, "msg", ""), t_end=float(np.asarray(tr.t)[-1]), wall=time.time() - t0,
             last_event_t=ts[-1], limiter_events_after_clearing=sum(1 for t, e in zip(ts, tr.events) if t > 0.6 + 1e-9 and "limit" in e["name"]))
    out.append(r); print(r, flush=True)
    json.dump(out, open("results/e23b_descent_direction.json", "w"), indent=1)
