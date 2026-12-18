"""E21 - Level 3 (C3, bus-16 fault, h = 5 ms): independent high-accuracy reference for the event-aware sensitivities.

For the five parameters of the Level-3 accuracy test, central differences at several perturbation sizes and
their Richardson extrapolation (which removes the eps^2 truncation term) are compared with the event-aware
sensitivities over (i) the steps outside +-3h of every event, (ii) all steps, (iii) the steps inside the windows.
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

prob = ieee39_problem("C3_65pct")
m, sim, p = prob.m, prob.sim, prob.p_base
sel = prob.idx + [m.pidx("kL")]
sc = m.scenarios(8.0)[0]
h = 5e-3
t0 = time.time()
trA = sim.simulate(p, sc, h=h, sens_idx=sel)
print("sens sim", time.time() - t0, "events", len(trA.events), "ok", trA.ok, flush=True)
names_A = [e["name"] for e in trA.events]
inwin = np.zeros(len(trA.t), bool)
for e in trA.events:
    inwin |= np.abs(trA.t - e["t"]) <= 3 * h
outwin = ~inwin
allm = np.ones(len(trA.t), bool)


def stack(tr):
    return np.concatenate([tr.x, tr.y], 1)


def rel(a, b, mask):
    return float(np.linalg.norm((a - b)[mask]) / (np.linalg.norm(b[mask]) + 1e-14))


out = dict(n_events=len(trA.events), h=h, rows=[])
EPS = [1e-6, 5e-7, 1e-7, 5e-8, 1e-8]
for j in range(0, len(sel), max(1, len(sel) // 4)):
    i = sel[j]
    VE = np.concatenate([trA.Sx[:, :, j], trA.Sy[:, :, j]], 1)
    FD, same = {}, {}
    for rel_eps in EPS:
        eps = rel_eps * max(abs(p[i]), 1)
        pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
        a = sim.simulate(pp, sc, h=h); b = sim.simulate(pm, sc, h=h)
        same[rel_eps] = bool(a.ok and b.ok and [e["name"] for e in a.events] == names_A == [e["name"] for e in b.events])
        if a.ok and b.ok and len(a.t) == len(b.t) == len(trA.t):
            FD[rel_eps] = (stack(a) - stack(b)) / (2 * eps)
    r = dict(param=m.pnames[i], same_events=same)
    for e1, e2 in [(1e-6, 5e-7), (1e-7, 5e-8)]:
        if e1 in FD and e2 in FD:
            R = (4 * FD[e2] - FD[e1]) / 3.0
            r[f"rich_{e1:g}_{e2:g}"] = dict(out=rel(VE, R, outwin), all=rel(VE, R, allm), inwin=rel(VE, R, inwin))
    for rel_eps, F in FD.items():
        r[f"cen_{rel_eps:g}"] = dict(out=rel(VE, F, outwin), all=rel(VE, F, allm), inwin=rel(VE, F, inwin))
    out["rows"].append(r)
    print(r, flush=True)
json.dump(out, open("results/e21_c3_reference.json", "w"), indent=1)
