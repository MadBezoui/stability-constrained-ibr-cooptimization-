"""E15 - Level 3 (C3), joint co-optimization (E10) repeated with failure penalties 1 and 20 instead of 5."""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem
from varsens.opt.trsqp import trsqp

pen = float(sys.argv[1])
prob = ieee39_problem("C3_65pct", with_fault=True)
prob.fail_penalty = pen
_sim = prob.sim.simulate
fails = []


def counted(*a, **k):
    tr = _sim(*a, **k)
    if not tr.ok:
        fails.append(getattr(tr, "msg", ""))
    return tr


prob.sim.simulate = counted
u0 = prob.p_base[prob.idx].copy()
t0 = time.time()
u, hist = trsqp(prob, u0, "ve", maxit=25)
wall = time.time() - t0
J, _, c, _, vals = prob.evaluate(u, None)
json.dump(dict(penalty=pen, u=u.tolist(), J=J, c=c.tolist(), vals=vals, sims=prob.n_sims, wall=wall, n_failed_sims=len(fails), fail_msgs=fails,
               iters=len(hist), hist=[dict(J=h["J"], viol=h["viol"], delta=h["delta"], sims=h["sims"]) for h in hist]),
          open(f"results/e15_penalty_{pen:g}.json", "w"), indent=1, default=float)
print("E15", pen, "J", J, "maxc", c.max(), "sims", prob.n_sims, "failed", len(fails), "wall", wall, "rel. change vs u0", np.max(np.abs(u - u0) / (prob.ub - prob.lb)))
