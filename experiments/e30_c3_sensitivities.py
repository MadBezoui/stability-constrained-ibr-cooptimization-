"""E30 - Level 3 (C3, bus-16 fault, h = 5 ms): sensitivities through the limiter events that follow the fault.

For the 16 decisions and the load factor, the sensitivities with and without event terms are compared with Richardson-
extrapolated central differences (perturbation pairs of E21, the better one is kept) over the steps outside +-3h of every event.
The traces of one parameter (set-point of the plant at bus 35) are stored for the figure: angle of the plant at bus 30 relative
to the center of inertia (COI), and COI frequency.

usage: python experiments/e30_c3_sensitivities.py <worker> <n_workers>   (then: ... merge)
"""
import glob, json, sys, time
import numpy as np

sys.path.insert(0, ".")
if sys.argv[1] == "merge":
    parts = [json.load(open(f)) for f in sorted(glob.glob("results/e30_part_*.json"))]
    out = {k: v for q in parts for k, v in q.items() if k != "rows"}
    out["rows"] = sorted((r for q in parts for r in q["rows"]), key=lambda r: r["j"])
    json.dump(out, open("results/e30_c3_sensitivities.json", "w"), default=float)
    print(len(out["rows"]), "parameters", "max event-aware", max(r["event_aware"] for r in out["rows"]), "max without", max(r["none"] for r in out["rows"]))
    sys.exit()

from varsens.cases import ieee39_problem

w, nw = int(sys.argv[1]), int(sys.argv[2])
prob = ieee39_problem("C3_65pct")
m, sim, p = prob.m, prob.sim, prob.p_base
sel = prob.idx + [m.pidx("kL")]
sc = m.scenarios(8.0)[0]
h = 5e-3
PLOT = "P_35"
A = sim.simulate(p, sc, h=h, sens_idx=sel)
N = sim.simulate(p, sc, h=h, sens_idx=sel, event_aware=False)
names = [e["name"] for e in A.events]
out = np.ones(len(A.t), bool)
for e in A.events:
    out &= np.abs(A.t - e["t"]) > 3 * h
stack = lambda tr: np.concatenate([tr.x, tr.y], 1)
rel = lambda a, b: float(np.linalg.norm((a - b)[out]) / np.linalg.norm(b[out]))
BUS = [int(g["bus"]) for g in m.sync] + [int(g["bus"]) for g in m.gfm]
nx = list(m.xnames)
iw, idl = [nx.index(f"w_{b}") for b in BUS], [nx.index(f"d_{b}") for b in BUS]
W = np.r_[np.asarray(m.M_sg, float), np.asarray(m.gfm_params(p)[1], float)]
coi = lambda S, i: S[:, i] @ W / W.sum()
ang = lambda S: S[:, nx.index("d_30")] - coi(S, idl)
frq = lambda S: 60 * coi(S, iw)
res = dict(rows=[])
if w == 0:
    res.update(h=h, n_events=len(A.events), events=[(float(e["t"]), e["name"]) for e in A.events], gfm=[int(g["bus"]) for g in m.gfm],
               gfl=[int(g["bus"]) for g in m.gfl], ok=bool(A.ok))
t0 = time.time()
for j, i in enumerate(sel):
    if j % nw != w:
        continue
    va, vn = (np.concatenate([S.Sx[:, :, j], S.Sy[:, :, j]], 1) for S in (A, N))
    best = None
    for e1 in (1e-6, 1e-7):
        F, same = [], True
        for e in (e1, e1 / 2):
            d = e * max(abs(p[i]), 1)
            q1, q2 = p.copy(), p.copy(); q1[i] += d; q2[i] -= d
            a, b = sim.simulate(q1, sc, h=h), sim.simulate(q2, sc, h=h)
            same &= a.ok and b.ok and [v["name"] for v in a.events] == names == [v["name"] for v in b.events]
            F.append((stack(a) - stack(b)) / (2 * d))
        ref = (4 * F[1] - F[0]) / 3
        q = dict(j=j, param=m.pnames[i], pair=e1, same_events=bool(same), event_aware=rel(va, ref), none=rel(vn, ref))
        if best is None or q["event_aware"] < best[0]["event_aware"]:
            best = (q, ref)
    res["rows"].append(best[0])
    if m.pnames[i] == PLOT:
        k = A.t <= 2.7
        X = lambda S: dict(angle=ang(S)[k].tolist(), freq=frq(S)[k].tolist())
        res["traces"] = dict(param=PLOT, t=A.t[k].tolist(), outside=out[k].tolist(), event_aware=X(A.Sx[:, :, j]), none=X(N.Sx[:, :, j]),
                             fd=X(best[1][:, :A.x.shape[1]]))
    json.dump(res, open(f"results/e30_part_{w}.json", "w"), default=float)
    print(best[0], f"{time.time() - t0:.0f}s", flush=True)
