"""E9 - IEEE-39: event-aware vs continuous-only sensitivities against central FD (same protocol as E3a)."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

CASES = sys.argv[1:] or ["C1_23pct", "C3_65pct", "C5_84pct"]
OUT = "results/e9_ieee39_naive.json"
try:
    rows = [r for r in json.load(open(OUT)) if r["case"] not in CASES]   # keep rows of other cases
except FileNotFoundError:
    rows = []
for case in CASES:
    prob = ieee39_problem(case)
    m, sim = prob.m, prob.sim
    p = prob.p_base
    sel = prob.idx + [m.pidx("kL")]
    for sc in m.scenarios(8.0):
        trA = sim.simulate(p, sc, h=5e-3, sens_idx=sel, event_aware=True)
        trN = sim.simulate(p, sc, h=5e-3, sens_idx=sel, event_aware=False)
        mask = np.ones(len(trA.t), bool)
        for e in trA.events:
            mask &= np.abs(trA.t - e["t"]) > 3 * 5e-3
        eA, eN = [], []
        for j in range(0, len(sel), max(1, len(sel) // 4)):
            i = sel[j]; eps = 1e-6 * max(abs(p[i]), 1)
            pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
            a = sim.simulate(pp, sc, h=5e-3); b = sim.simulate(pm, sc, h=5e-3)
            if a.ok and b.ok and len(a.t) == len(b.t) == len(trA.t) and len(a.events) == len(b.events) == len(trA.events):
                FD = np.concatenate([a.x - b.x, a.y - b.y], 1) / (2 * eps)
                nrm = np.linalg.norm(FD[mask]) + 1e-14
                for tr, lst in ((trA, eA), (trN, eN)):
                    VE = np.concatenate([tr.Sx[:, :, j], tr.Sy[:, :, j]], 1)
                    lst.append(float(np.linalg.norm((VE - FD)[mask]) / nrm))
        r = dict(case=case, scenario=sc.name, ok=bool(trA.ok), n_events=len(trA.events), n_checked=len(eA),
                 err_event_aware=max(eA) if eA else None, err_continuous=max(eN) if eN else None)
        rows.append(r); print(r, flush=True)
order = ["C1_23pct", "C3_65pct", "C5_84pct"]
rows.sort(key=lambda r: (order.index(r["case"]), r["scenario"]))
json.dump(rows, open(OUT, "w"), indent=1)
print("E9 done")
