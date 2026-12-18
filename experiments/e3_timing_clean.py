"""Clean (no concurrent jobs) timing of plain vs sensitivity-augmented simulations on IEEE-39 cases."""
import json, sys, time
sys.path.insert(0, ".")
from varsens.cases import ieee39_problem
rows = []
for case in ["C1_23pct", "C3_65pct", "C5_84pct"]:
    prob = ieee39_problem(case); m, sim, p = prob.m, prob.sim, prob.p_base
    sel = prob.idx + [m.pidx("kL")]
    for sc in m.scenarios(8.0):
        sim.simulate(p, sc, h=5e-3); sim.simulate(p, sc, h=5e-3, sens_idx=sel)
        ts = []; tss = []
        for rep in range(2):
            t0 = time.time(); sim.simulate(p, sc, h=5e-3); ts.append(time.time() - t0)
            t0 = time.time(); tr = sim.simulate(p, sc, h=5e-3, sens_idx=sel); tss.append(time.time() - t0)
        r = dict(case=case, scenario=sc.name, ok=bool(tr.ok), msg=tr.msg, t_end=float(tr.t[-1]),
                 n_par=len(sel), events=len(tr.events), t_sim=min(ts), t_sens=min(tss),
                 ratio=min(tss) / min(ts), speedup_vs_central_fd=2 * len(sel) * min(ts) / min(tss),
                 speedup_vs_forward_fd=(len(sel) + 1) * min(ts) / min(tss))
        rows.append(r); print(r, flush=True)
json.dump(rows, open("results/e3_timing_clean.json", "w"), indent=1)
