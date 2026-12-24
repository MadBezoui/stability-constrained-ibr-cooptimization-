"""E28 - Level 2: sampled nadir and RoCoF after the islanding for the designs of the table, and the table itself.

usage: python experiments/e28_design_table.py [out_dir]     (with out_dir: only format the stored results)
"""
import json, os, sys
import numpy as np

sys.path.insert(0, ".")
J = lambda f: json.load(open(f"results/{f}.json"))
T = J("e8_microgrid_traces")
D = [("initial design", T["initial|metrics"]["u"], T["initial|metrics"]["J"], False),
     ("economic dispatch only", J("e2_economic")["u"], J("e2_economic")["J"], False),
     ("dispatch, then controls", J("e2_sequential")["u"], J("e2_sequential")["J"], False),
     ("inertia design", T["local|metrics"]["u"], T["local|metrics"]["J"], False),
     ("differential evolution", J("e2_de")["u"], J("e2_de")["J"], False),
     ("reserve design (proposed)", T["multistart|metrics"]["u"], T["multistart|metrics"]["J"], True),
     ("robust, $N=12$ (proposed)", T["robust12|metrics"]["u"], T["robust12|metrics"]["J"], True)]
if len(sys.argv) < 2:
    from varsens.cases import microgrid_problem
    prob = microgrid_problem()
    rows = []
    for name, u, j, _ in D:
        p = prob.p_of(np.array(u))
        x0, y0, _, _ = prob.sim.equilibrium(p)
        tr = prob.sim.simulate(p, prob.sc["unintentional_islanding"], h=prob.h, init=(x0, y0, None, None))
        f = 50 * np.asarray(tr.x)[:, 1]
        K = int(round(0.1 / prob.h))
        rows.append(dict(name=name, u=list(map(float, u)), J=float(j), nadir=float(f.min()), rocof=float(np.abs(f[K:] - f[:-K]).max() / 0.1),
                         ok=bool(tr.ok), events=[(float(e["t"]), str(e["name"])) for e in tr.events]))
        print(rows[-1], flush=True)
    json.dump(rows, open("results/e28_design_table.json", "w"), indent=0)
else:
    num = lambda v, n: (r"$-$" if round(v, n) < 0 else "") + f"{abs(v):.{n}f}"
    os.makedirs(sys.argv[1] + "/tables", exist_ok=True)
    with open(sys.argv[1] + "/tables/tab_designs.tex", "w") as o:
        for r, d in zip(J("e28_design_table"), D):
            P, a, M, Dd, nq, R = r["u"]
            red = lambda s, bad: r"\bad{%s}" % s if bad else s
            o.write((r"\ours " if d[3] else "") + " & ".join([d[0], num(P, 2), num(M, 1), num(Dd, 0), num(nq, 2), num(R, 2),
                    red(num(r["nadir"], 2), r["nadir"] < 49), red(num(r["rocof"], 3 if 2.0 + 1e-3 < r["rocof"] < 2.005 else 2), r["rocof"] > 2.0 + 1e-3), num(r["J"], 3)]) + r" \\" + "\n")
