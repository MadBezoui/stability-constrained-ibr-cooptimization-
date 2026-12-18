"""E19 - Level 2: are the final designs inside a region of constant event sequence?

For every final design (local and multi-start optimum of the Level-2 co-optimization, scenario designs of the robustness study) and every
contingency, the event sequence (event name and grid interval; also the names only) is compared with the sequence at perturbed
decisions z + eps*d (scaled decision coordinates, random unit directions d, components at a bound perturbed
inward). Also reported: the closest approach of any state-event instant to a grid point.
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_LB, MG_UB
from varsens.uncertainty.data import XiSampler

lb, ub = np.array(MG_LB), np.array(MG_UB)
h = 2e-3
prob = microgrid_problem()
m, sim = prob.m, prob.sim
scs = m.scenarios(3.0)
XI = ["Pav", "kL", "kZg", "t_c"]
D = np.load("results/uncertainty_data.npz")
xi_train = XiSampler(D["pv_err"], D["load_err"]).sample(12, seed=1000)

designs = {
    "local": (np.array(json.load(open("results/e2_slsqp.json"))["u"]), "det"),
    "multistart": (np.array(json.load(open("results/e2_multistart.json"))["u"]), "det"),
    "rob3": (np.array(json.load(open("results/e4_train_rob3.json"))["u"]), "rob"),
    "rob6": (np.array(json.load(open("results/e4_train_rob6.json"))["u"]), "rob"),
    "rob12": (np.array(json.load(open("results/e4_train_rob12.json"))["u"]), "rob"),
    "rob24": (np.array(json.load(open("results/e11_rob24_s1000.json"))["u"]), "rob"),
}
which = sys.argv[1:] or list(designs)


def seq(tr):
    s = []
    for e in tr.events:
        c = e["t"] / h
        k = int(round(c))
        s.append((e["name"], f"g{k}" if abs(c - k) < 1e-9 else int(np.floor(c))))
    return tuple(s)


def names(tr):
    return tuple(e["name"] for e in tr.events)


TIME_EVENTS = ("fault0_on", "fault2_on", "pcc_open", "fault0_clear_open_pcc", "fault2_clear")


def state_margin(tr):
    """closest approach (s) of an independent state event (not a cascade at a time-event instant) to a grid point"""
    t_time = [e["t"] for e in tr.events if e["name"] in TIME_EVENTS]
    ms = [abs(e["t"] / h - round(e["t"] / h)) * h for e in tr.events
          if e["name"] not in TIME_EVENTS and all(abs(e["t"] - tt) > 1e-12 for tt in t_time)]
    return min(ms) if ms else None


def run(u, xi):
    p = prob.p_base.copy()
    for n, v in zip(XI, xi):
        p[m.pidx(n)] = v
    idx = [m.pidx(n) for n in prob.dec]
    p[idx] = u
    x0, y0, _, _ = sim.equilibrium(p)
    return {sc.name: sim.simulate(p, sc, h=h, init=(x0, y0, None, None)) for sc in scs}


rng = np.random.default_rng(5)
out = {}
for name in which:
    u, kind = designs[name]
    z = (u - lb) / (ub - lb)
    if kind == "det":
        xis, K, EPS = [np.array([0.6, 1.0, 1.0, 0.15])], 20, [1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1]
    else:
        xis, K, EPS = [np.array([0.6, 1.0, 1.0, 0.15])] + [xi_train[k] for k in range(4)], 6, [1e-4, 1e-2, 1e-1]
    dirs = rng.normal(size=(K, len(z)))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    res = dict(u=u.tolist(), eps=EPS, K=K, cases=[])
    t0 = time.time()
    for xi in xis:
        base = run(u, xi)
        bs = {k: seq(t) for k, t in base.items()}
        row = dict(xi=xi.tolist(), n_events={k: len(v) for k, v in bs.items()}, ok={k: bool(base[k].ok) for k in base},
                   margin_state_ms={k: (None if state_margin(base[k]) is None else 1e3 * state_margin(base[k])) for k in base},
                   same={str(e): {k: 0 for k in base} for e in EPS},
                   same_names={str(e): {k: 0 for k in base} for e in EPS})
        for e in EPS:
            for d in dirs:
                dd = d.copy()
                zp = z + e * dd
                flip = (zp < 0) | (zp > 1)
                dd[flip] *= -1
                zp = np.clip(z + e * dd, 0, 1)
                pert = run(lb + (ub - lb) * zp, xi)
                for k in base:
                    row["same"][str(e)][k] += int(pert[k].ok and seq(pert[k]) == bs[k])
                    row["same_names"][str(e)][k] += int(pert[k].ok and names(pert[k]) == names(base[k]))
        res["cases"].append(row)
        print(name, "xi", np.round(xi, 3), "events", row["n_events"], "margin(ms)", row["margin_state_ms"], "same", row["same"], "same_names", row["same_names"], flush=True)
    res["wall"] = time.time() - t0
    out[name] = res
    json.dump(res, open(f"results/e19_event_sequence_{name}.json", "w"), indent=1, default=float)
print("done")
