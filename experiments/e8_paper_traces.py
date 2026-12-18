"""E8 - Time-domain traces used in the paper figures.

(a) Level 1: trajectories and the t_c / M sensitivities (event-aware VE, continuous-only VE, central FD).
(b) Level 2: responses of the initial, local-optimum, multi-start-optimum and robust designs.
(c) Level 3: C3 (65 % IBR) initial vs optimised design under the gen-32 trip and the bus-16 fault.
"""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from varsens.core.hybrid_dae import Simulator
from varsens.models.smib import SMIB
from varsens.cases import microgrid_problem, MG_U0, ieee39_problem
from varsens.metrics import evaluate

out = {}
# ------------------------------------------------------------------ (a) Level 1
m = SMIB(); sim = Simulator(m); p = m.p0.copy(); sc = m.fault_scenario(T=3.0)
names = ["Pref", "M", "D", "nq", "Xl", "Imax", "t_c"]
sel = [m.pidx(n) for n in names]
trA = sim.simulate(p, sc, h=2e-3, sens_idx=sel, event_aware=True)
trN = sim.simulate(p, sc, h=2e-3, sens_idx=sel, event_aware=False)
fd = {}
for n in ["t_c", "M"]:
    i = m.pidx(n); e = 1e-6 * max(abs(p[i]), 1.0)
    pp = p.copy(); pp[i] += e; pm = p.copy(); pm[i] -= e
    a = sim.simulate(pp, sc, h=2e-3); b = sim.simulate(pm, sc, h=2e-3)
    fd[n] = ((a.x - b.x) / (2 * e)).tolist()
er, ei = None, None
iy = np.hypot(trA.y[:, 2], trA.y[:, 3])
np.savez("results/e8_smib.npz", t=trA.t, x=trA.x, y=trA.y, iabs=iy,
         SxA_tc=trA.Sx[:, :, names.index("t_c")], SxN_tc=trN.Sx[:, :, names.index("t_c")],
         SxA_M=trA.Sx[:, :, names.index("M")], SxN_M=trN.Sx[:, :, names.index("M")],
         FD_tc=np.array(fd["t_c"]), FD_M=np.array(fd["M"]),
         ev_t=np.array([e["t"] for e in trA.events]), ev_name=np.array([e["name"] for e in trA.events]))
print("smib done", [(round(e["t"], 4), e["name"]) for e in trA.events], flush=True)

# ------------------------------------------------------------------ (b) Level 2 designs
prob = microgrid_problem()
mg = prob.m
designs = {
    "initial": np.array(MG_U0),
    "local": np.array(json.load(open("results/e2_slsqp.json"))["u"]),
    "multistart": np.array(json.load(open("results/e2_multistart.json"))["u"]),
    "robust12": np.array(json.load(open("results/e4_train_rob12.json"))["u"]),
}
traces = {}
for dn, u in designs.items():
    pu = prob.p_of(u)
    J, _, c, _, vals = prob.evaluate(u, None)
    for s in mg.scenarios(3.0):
        tr = prob.sim.simulate(pu, s, h=2e-3)
        f = 50 * tr.x[:, 1]
        V0 = np.hypot(tr.y[:, 0], tr.y[:, 1]); V2 = np.hypot(tr.y[:, 4], tr.y[:, 5])
        ig = np.hypot(tr.y[:, 6], tr.y[:, 7])
        traces[f"{dn}|{s.name}"] = dict(t=tr.t.tolist(), f=f.tolist(), V0=V0.tolist(), V2=V2.tolist(),
                                        ig=ig.tolist(), ok=tr.ok,
                                        events=[(float(e["t"]), e["name"]) for e in tr.events])
    traces[f"{dn}|metrics"] = dict(J=J, c=c.tolist(), vals=vals, u=u.tolist())
    print(dn, "J", round(J, 4), "max viol", float(np.max(c)), flush=True)
json.dump(traces, open("results/e8_microgrid_traces.json", "w"))

# ------------------------------------------------------------------ (c) Level 3 C3 initial vs optimised
opt = json.load(open("results/e3_opt_C3_65pct_slsqp.json"))
prob3 = ieee39_problem("C3_65pct", with_fault=True)
m3 = prob3.m
res3 = {}
for tag, u in [("initial", np.array(opt["u0"])), ("optimised", np.array(opt["u"]))]:
    J, _, c, _, vals = prob3.evaluate(u, None)
    pu = prob3.p_of(u)
    tr = prob3.sim.simulate(pu, m3.scenarios(8.0)[1], h=5e-3)
    w = np.asarray(m3.coi_omega(tr.x, tr.y, pu))
    trf = prob3.sim.simulate(pu, m3.scenarios(8.0)[0], h=5e-3)
    V = np.asarray(m3.bus_vmag(trf.y))
    res3[tag] = dict(J=J, c=c.tolist(), vals=vals, t=tr.t.tolist(), f=(60 * w).tolist(),
                     tf=trf.t.tolist(), Vmin_load=V.min(1).tolist(), ok_fault=trf.ok, n_ev_fault=len(trf.events),
                     msg=trf.msg)
    print("C3", tag, "J", J, vals, "fault ok", trf.ok, len(trf.events), flush=True)
json.dump(dict(res3=res3, cons=[cn.name for cn in prob3.cons]), open("results/e8_ieee39_C3.json", "w"))
print("E8 done")
