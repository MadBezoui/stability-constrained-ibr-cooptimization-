"""E23 - Level 3 (C3): proximity of simulation failures to the final iterate of the fault-constrained run.

The final iterate u* of the trust-region SQP run of E10/E15 is perturbed by eps along K random unit directions of the
scaled decisions (components at a bound are perturbed inward); the bus-16 fault is simulated at h = 5 ms. Reported: the
number of failed simulations, their messages and the number of events, for eps = 1e-5, 1e-4 (the final trust radius), 1e-3.
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

K = int(sys.argv[1]) if len(sys.argv) > 1 else 20
EPS = [1e-5, 1e-4, 1e-3]
prob = ieee39_problem("C3_65pct")
sc = prob.sc["bus16_fault_line_trip"]
lb, ub = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
u = np.array(json.load(open("results/e15_penalty_5.json"))["u"])
z = (u - lb) / (ub - lb)
rng = np.random.default_rng(11)
dirs = rng.normal(size=(K, len(z)))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)


def run(uu):
    t0 = time.time()
    tr = prob.sim.simulate(prob.p_of(uu), sc, h=5e-3)
    return tr, time.time() - t0


tr0, w0 = run(u)
print("final iterate: ok", tr0.ok, "events", len(tr0.events), "msg", getattr(tr0, "msg", ""), f"({w0:.1f}s)", flush=True)
out = dict(u=u.tolist(), base=dict(ok=bool(tr0.ok), events=len(tr0.events), msg=getattr(tr0, "msg", "")), K=K, eps=EPS, runs=[])
for e in EPS:
    nfail, msgs = 0, []
    for d in dirs:
        dd = d.copy()
        zp = z + e * dd
        dd[(zp < 0) | (zp > 1)] *= -1
        uu = lb + (ub - lb) * np.clip(z + e * dd, 0, 1)
        tr, w = run(uu)
        if not tr.ok:
            nfail += 1
            msgs.append(getattr(tr, "msg", ""))
    out["runs"].append(dict(eps=e, n_failed=nfail, msgs=msgs))
    print(f"eps={e:g}: {nfail}/{K} failed; messages: {sorted(set(msgs))}", flush=True)
    json.dump(out, open("results/e23_final_iterate_failures.json", "w"), indent=1, default=float)
print("E23 done")
