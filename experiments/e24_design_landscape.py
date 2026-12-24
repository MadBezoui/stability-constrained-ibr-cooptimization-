"""E24 - Level 2: map of the best attainable objective over virtual inertia M and FFR reserve R_ffr.

For every (M, R_ffr) of a grid, the remaining decisions (P*, alpha, D, n_q) are optimized under all eight constraints with
SLSQP and event-aware gradients. Solves are warm-started along R_ffr, once downwards and once upwards, and the better feasible
result is kept. The solves use the constraints of the islanding scenario; the other two scenarios are then checked, and the solve
is repeated with all constraints if one of them is violated. The two minima of the map are the inertia design (one start) and the
reserve design (five starts) of E2.

Further passes (refine) solve again, from the solutions of the neighboring points, the points whose objective exceeds the median
of their neighborhood by more than a tolerance. The stored map comes from two such passes, with tolerances 1e-3 and 3e-3.

usage: python experiments/e24_design_landscape.py <worker> <n_workers> [M_min]   (then: ... merge)
       python experiments/e24_design_landscape.py refine <worker> <n_workers> [tolerance]    (then: ... merge)
"""
import glob, json, os, sys, time
import numpy as np

sys.path.insert(0, ".")
MS = np.array([1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20], float)
RS = np.linspace(0.0, 0.6, 13)
MAX_EVAL, FEAS = 16, 3e-3      # scaled violation: 0.003 Hz/s on the RoCoF



def better(a, b):
    if b is None:
        return True
    fa, fb = a["viol"] <= FEAS, b["viol"] <= FEAS
    return a["J"] < b["J"] if fa and fb else (fa if fa != fb else a["viol"] < b["viol"])


if sys.argv[1] == "merge":
    best = {}
    for f in sorted(glob.glob("results/e24_part_*.json")):
        for r in json.load(open(f)):
            k = (r["M"], round(r["R"], 6))
            if better(r, best.get(k)):
                best[k] = r
    rows = [best[k] for k in sorted(best)]
    json.dump(dict(M=MS.tolist(), R=RS.tolist(), rows=rows), open("results/e24_design_landscape.json", "w"), indent=0)
    print(len(rows), "points of", len(MS) * len(RS)); sys.exit()

from scipy.optimize import minimize
from varsens.cases import microgrid_problem, MG_DEC, MG_LB, MG_UB

REFINE = sys.argv[1] == "refine"
w, nw = (int(a) for a in (sys.argv[2:4] if REFINE else sys.argv[1:3]))
prob = microgrid_problem()
keep = [0, 1, 3, 4]
prob.dec = [MG_DEC[i] for i in keep]
prob.idx = [prob.m.pidx(n) for n in prob.dec]
prob.lb, prob.ub = np.array(MG_LB)[keep], np.array(MG_UB)[keep]
iM, iR = prob.m.pidx("M"), prob.m.pidx("Rffr")
base = prob.p_base.copy()
ALL = list(prob.cons)
ISL = [c for c in ALL if c.scenario == "unintentional_islanding"]


class Stop(Exception):
    pass


def solve(M, R, u0):
    pb = base.copy(); pb[iM] = M; pb[iR] = R
    prob.p_base = pb
    prob.cons = ISL
    r = run(M, R, u0)
    prob.cons = ALL
    c = prob.evaluate(np.array(r["u"]), None)[2]
    r["c"], r["viol"], r["resolved"] = c.tolist(), float(max(c.max(), 0.0)), False
    if r["viol"] > FEAS and max(c[3:]) > FEAS:
        r = dict(run(M, R, r["u"]), resolved=True)
    return r


def run(M, R, u0):
    """Best feasible iterate of SLSQP within MAX_EVAL evaluations (least infeasible one if none is feasible)."""
    lb, sc, cache, log = prob.lb, prob.ub - prob.lb, {}, []

    def ev(z):
        k = tuple(np.round(z, 13))
        if k not in cache:
            if len(cache) >= MAX_EVAL:
                raise Stop
            u = lb + sc * np.clip(z, 0, 1)
            J, gJ, c, gc, vals = prob.evaluate(u, "ve")
            cache[k] = (J, gJ * sc, c, gc * sc)
            log.append(dict(M=float(M), R=float(R), u=u.tolist(), J=float(J), viol=float(max(c.max(), 0.0)), c=c.tolist(),
                            nadir=vals["isl_nadir"], rocof=vals["isl_rocof"]))
        return cache[k]

    cons = [{"type": "ineq", "fun": lambda z: -ev(z)[2], "jac": lambda z: -ev(z)[3]}]
    conv = False
    try:
        r = minimize(lambda z: ev(z)[0], (np.asarray(u0) - lb) / sc, jac=lambda z: ev(z)[1], bounds=[(0, 1)] * len(lb),
                     constraints=cons, method="SLSQP", options=dict(maxiter=40, ftol=2e-6))
        conv = bool(r.success)
    except Stop:
        pass
    feas = [q for q in log if q["viol"] <= FEAS]
    best = min(feas, key=lambda q: q["J"]) if feas else min(log, key=lambda q: q["viol"])
    return dict(best, conv=conv, evals=len(log))


out = {}
t0 = time.time()
if REFINE:
    tol, part = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3, f"results/e24_part_refine{w}.json"
    if os.path.exists(part):                               # keep the results of the previous pass
        out = {(int(np.argmin(abs(MS - r["M"]))), int(np.argmin(abs(RS - r["R"])))): r for r in json.load(open(part))}
    L = json.load(open("results/e24_design_landscape.json"))
    T = {(int(np.argmin(abs(MS - r["M"]))), int(np.argmin(abs(RS - r["R"])))): r for r in L["rows"]}
    near = lambda k, j: [q for q in ((k - 1, j), (k + 1, j), (k, j - 1), (k, j + 1)) if q in T]
    todo = [q for q in sorted(T) if T[q]["J"] > np.median([T[a]["J"] for a in near(*q)]) + tol]
    print("points to refine", [(MS[k], round(RS[j], 2)) for k, j in todo], flush=True)
    for n, (k, j) in enumerate(todo):
        if n % nw != w:
            continue
        for a in near(k, j):
            r = solve(MS[k], RS[j], np.array(T[a]["u"]))
            if better(r, out.get((k, j))):
                out[(k, j)] = r
        json.dump(list(out.values()), open(part, "w"), default=float)
        print(f"M={MS[k]:g} R={RS[j]:.2f} J={T[(k, j)]['J']:.4f} -> {out[(k, j)]['J']:.4f} viol={out[(k, j)]['viol']:.1e} {time.time() - t0:.0f}s", flush=True)
    sys.exit()
M0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0      # optional: only the rows M >= M0
for k, M in enumerate(MS):
    if k % nw != w or M < M0:
        continue
    u = np.array([-0.5, 1.0, 60.0, 0.15])
    for direction in (-1, 1):
        for j in (range(len(RS)) if direction == 1 else range(len(RS) - 1, -1, -1)):
            r = solve(M, RS[j], u)
            if better(r, out.get((k, j))):
                out[(k, j)] = r
            b = out[(k, j)]
            u = np.array(b["u"]) if b["viol"] <= FEAS else np.array([-0.2, 1.0, 50.0, 0.15])
            json.dump(list(out.values()), open(f"results/e24_part_{w}.json", "w"), default=float)
            print(f"M={M:g} R={RS[j]:.2f} dir={direction} J={r['J']:.4f} viol={r['viol']:.1e} evals={r['evals']} "
                  f"conv={r['conv']} all={r['resolved']} u={np.round(r['u'], 3).tolist()} {time.time() - t0:.0f}s", flush=True)
print("worker", w, "finished", time.time() - t0)
