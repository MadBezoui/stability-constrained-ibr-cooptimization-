"""E7 - Small-signal indicators: eigenvalues of the reduced Jacobian
A = f_x - f_y g_y^{-1} g_x at the grid-connected equilibrium of the microgrid, before/after optimisation."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
import os; os.makedirs("figures", exist_ok=True)
from varsens.cases import microgrid_problem, MG_U0


def eig_report(prob, u):
    p = prob.p_of(np.asarray(u))
    x, y, _, _ = prob.sim.equilibrium(p)
    fx, fy, gx, gy = [np.asarray(a) for a in prob.sim._fns(prob.m.mode0)["jac"](x, y, p)]
    A = fx - fy @ np.linalg.solve(gy, gx)
    lam = np.linalg.eigvals(A)
    osc = lam[np.abs(lam.imag) > 1e-6]
    zeta = -osc.real / np.abs(osc) if len(osc) else np.array([1.0])
    return lam, dict(max_real=float(lam.real.max()), min_damping=float(zeta.min()),
                     dominant=str(lam[np.argmax(lam.real)]))


prob = microgrid_problem()
sols = {"initial (economic dispatch, default control)": MG_U0}
for tag, f in [("TR-SQP / VE optimum (local)", "results/e2_ve.json"), ("multi-start VE optimum", "results/e2_multistart.json"),
               ("DE optimum", "results/e2_de.json")]:
    try:
        sols[tag] = json.load(open(f))["u"]
    except FileNotFoundError:
        pass
out = {}
fig, ax = plt.subplots(figsize=(6, 4))
for k, (tag, u) in enumerate(sols.items()):
    lam, rep = eig_report(prob, u)
    out[tag] = dict(u=list(u), **rep, eig=[[float(l.real), float(l.imag)] for l in lam])
    ax.scatter(lam.real, lam.imag, s=18, marker="ox+^"[k % 4], label=tag)
    print(tag, rep)
ax.set_xlim(-120, 5); ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("Re λ (1/s)"); ax.set_ylabel("Im λ (rad/s)"); ax.legend(fontsize=7)
ax.set_title("Microgrid small-signal eigenvalues (grid-connected)")
fig.tight_layout(); fig.savefig("figures/fig_e7_eigenvalues.png", dpi=150)
json.dump(out, open("results/e7_small_signal.json", "w"), indent=1)
