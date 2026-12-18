"""E18 - failed simulations in the Level-2 optimizations: counts and distance of the failed trial points from
the final design (scaled decision coordinates, max-norm).

usage: python e18_failure_counts.py slsqp | trsqp | ms | rob <N> <seed>
Re-runs the Level-2 optimizations (event-aware, from u0 / five starts) and of the scenario designs with a
failure counter wrapped around the simulator; the final designs must reproduce the stored ones.
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.core.hybrid_dae import Simulator
from varsens.cases import microgrid_problem, MG_U0, MG_DEC, MG_LB, MG_UB
from varsens.opt.trsqp import trsqp, slsqp
from varsens.opt.sampled import SampledProblem
from varsens.uncertainty.data import XiSampler

run = sys.argv[1]
fails, calls = [], [0]
_sim = Simulator.simulate


def counted(self, p, sc, *a, **k):
    tr = _sim(self, p, sc, *a, **k)
    calls[0] += 1
    if not tr.ok:
        idx = [self.m.pidx(n) for n in MG_DEC]
        fails.append(dict(u=np.asarray(p)[idx].tolist(), scenario=sc.name, msg=getattr(tr, "msg", "")))
    return tr


Simulator.simulate = counted
lb, ub = np.array(MG_LB), np.array(MG_UB)
u0 = np.array(MG_U0, float)
out = dict(run=run)
t0 = time.time()
if run == "slsqp":
    prob = microgrid_problem()
    u, hist = slsqp(prob, u0, "ve", verbose=False)
    out.update(sims=prob.n_sims, u=u.tolist())
elif run == "trsqp":
    prob = microgrid_problem()
    u, hist = trsqp(prob, u0, "ve", maxit=40, verbose=False)
    out.update(sims=prob.n_sims, u=u.tolist())
elif run == "ms":
    from scipy.stats import qmc
    prob = microgrid_problem()
    starts = [u0] + list(lb + (ub - lb) * qmc.Sobol(6, seed=3).random(4))
    runs = []
    for s in starts:
        n0, f0 = prob.n_sims, len(fails)
        uu, hh = slsqp(prob, s, "ve", verbose=False)
        J, _, c, _, _ = prob.evaluate(uu, None)
        runs.append(dict(u=uu.tolist(), J=J, viol=float(max(c.max(), 0)), sims=prob.n_sims - n0, n_failed=len(fails) - f0))
        print(runs[-1], flush=True)
    out.update(sims=prob.n_sims, runs=runs, u=min([r for r in runs if r["viol"] <= 1e-4], key=lambda r: r["J"])["u"])
elif run == "rob":
    N, seed = int(sys.argv[2]), int(sys.argv[3])
    XI = ["Pav", "kL", "kZg", "t_c"]
    D = np.load("results/uncertainty_data.npz")
    xi = XiSampler(D["pv_err"], D["load_err"]).sample(N, seed=seed)
    prob = SampledProblem(microgrid_problem, XI, xi)
    start = np.array(json.load(open("results/e2_multistart.json"))["u"])
    u, hist = slsqp(prob, start, "ve", verbose=False)
    out.update(N=N, seed=seed, sims=prob.n_sims, u=u.tolist())
else:
    raise SystemExit("unknown run")

uf = np.array(out["u"])
for f in fails:
    f["dist"] = float(np.max(np.abs((np.array(f["u"]) - uf) / (ub - lb))))
out.update(n_calls=calls[0], n_failed=len(fails), fails=fails, wall=time.time() - t0)
fn = f"results/e18_failures_{run}" + (f"_{sys.argv[2]}_s{sys.argv[3]}" if run == "rob" else "") + ".json"
json.dump(out, open(fn, "w"), indent=1, default=float)
print("E18", run, "sims", out["sims"], "failed", len(fails), "wall", out["wall"], "min dist",
      min([f["dist"] for f in fails], default=None), flush=True)
