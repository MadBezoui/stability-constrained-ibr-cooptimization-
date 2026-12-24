"""E27 - Level 3 (C3): rotor and virtual-rotor angles relative to the center of inertia after the bus-16 fault, for the
initial and the frequency-only designs (h = 5 ms), written to results/e27_c3_angles.json."""
import json, sys
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

prob = ieee39_problem("C3_65pct")
m = prob.m
sc = prob.sc["bus16_fault_line_trip"]
opt = json.load(open("results/e3_opt_C3_65pct_slsqp.json"))
out = dict(sg=[int(g["bus"]) for g in m.sync], gfm=[int(g["bus"]) for g in m.gfm])
for tag, u in [("initial", np.array(opt["u0"])), ("frequency_only", np.array(opt["u"]))]:
    p = prob.p_of(u)
    tr = prob.sim.simulate(p, sc, h=5e-3)
    X, t = np.asarray(tr.x), np.asarray(tr.t)
    ns, ng = m.ns, m.ng
    ang = np.c_[X[:, 0:4 * ns:4], X[:, 4 * ns:4 * ns + 3 * ng:3]]
    om = np.c_[X[:, 1:4 * ns:4], X[:, 4 * ns + 1:4 * ns + 3 * ng:3]]
    Pr, M, D, nq = m.gfm_params(p)
    w = np.r_[np.asarray(m.M_sg, float), np.asarray(M, float)]
    coi = ang @ w / w.sum()
    out[tag] = dict(t=t.tolist(), dev=(ang - coi[:, None]).T.tolist(), f=(60 * om).T.tolist(), ok=bool(tr.ok), msg=tr.msg,
                    ns=ns, ng=ng, events=[(float(e["t"]), e["name"]) for e in tr.events])
    print(tag, "ok", tr.ok, tr.msg, "events", len(tr.events), "max dev", np.abs(ang - coi[:, None]).max(), flush=True)
json.dump(out, open("results/e27_c3_angles.json", "w"), default=float)
