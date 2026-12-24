"""Microgrid co-optimization: map of the best attainable objective with the solver paths, and convergence of the solvers.

usage: python experiments/fig_landscape.py <out_dir>
"""
import json, sys
import numpy as np

sys.path.insert(0, "experiments")
from figstyle import *
from matplotlib.colors import LinearSegmentedColormap

plt = use(sys.argv[1])
OUT = sys.argv[1]
FEAS, FEAS_MAP = 1e-4, 3e-3                 # scaled constraint violation: solvers (b), map (a, tolerance of E24)
DASH = (0, (4, 1.8))
paths = {g: json.load(open(f"results/e25_paths_{g}.json"))["runs"] for g in ("ve", "ve_naive")}
naive_final = json.load(open("results/e2_ms_naive.json"))["runs"]

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.10), gridspec_kw=dict(wspace=0.20, width_ratios=[1, 1.12]))
fig.subplots_adjust(left=0.055, right=0.995)

# ------------------------------------------------------------------ (a) map
ax = axs[0]
iM, iR = 2, 5
L = json.load(open("results/e24_design_landscape.json"))
M, R = np.array(L["M"]), np.array(L["R"])
Z = np.full((len(R), len(M)), np.nan)
for r in L["rows"]:
    if r["viol"] <= FEAS_MAP:
        Z[np.argmin(abs(R - r["R"])), np.argmin(abs(M - r["M"]))] = r["J"]
print("map: feasible points", np.isfinite(Z).sum(), "of", Z.size, "min", np.nanmin(Z), "max", np.nanmax(Z))
cm = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#A6A6A6"])
ax.contourf(M, R, Z, levels=np.linspace(0.083, 0.146, 43), cmap=cm, zorder=0, extend="both")
cs = ax.contour(M, R, Z, levels=[0.09, 0.10, 0.11, 0.12, 0.13], colors="#777777", linewidths=0.6, zorder=1)
ax.clabel(cs, fmt=lambda v: f"{v:.2f}", fontsize=5.8, inline_spacing=2)
for g, col, ls, zo in (("ve_naive", RED, DASH, 3), ("ve", BLUE, "-", 4)):
    for k, r in enumerate(paths[g]):
        H = np.array([q["u"] for q in r["hist"]])
        if g == "ve_naive" and k not in (2, 3):         # the other starts follow the event-aware paths
            continue
        if g == "ve_naive" and k == 3:                  # 511 iterates back and forth: first steps, then the infeasible end
            H = H[[0, 1, 2, 3, -1]]
            ax.plot(H[-1, iM], H[-1, iR], "X", ms=6.5, mfc=RED, mec="white", mew=0.7, zorder=7)
        ax.plot(H[:, iM], H[:, iR], color=col, ls=ls, lw=1.2, zorder=zo)
for r in paths["ve"]:
    ax.plot(r["start"][iM], r["start"][iR], "o", ms=4.4, mfc="white", mec=BLACK, mew=1.0, zorder=6)
ax.plot(16.26, 0, "D", ms=6, mfc=GREEN, mec="white", mew=0.7, zorder=7, clip_on=False)
ax.plot(1, 0.6, "*", ms=11, mfc=BLUE, mec="white", mew=0.7, zorder=7, clip_on=False)
BOX = dict(facecolor="white", edgecolor="none", alpha=0.85, boxstyle="square,pad=0.12")
note(ax, 1.75, 0.562, "reserve design (proposed)", color=BLUE, ha="left", va="center", bbox=BOX, zorder=8)
note(ax, 14.0, 0.075, "inertia design", color="#007700", ha="left", va="center", bbox=BOX, zorder=8)
note(ax, 13.9, 0.33, "without event terms", color=RED, ha="left", va="center", bbox=BOX, zorder=8)
ax.set_xlim(1, 20); ax.set_ylim(0, 0.6); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("virtual inertia $M$ (s)"); ax.set_ylabel(r"reserve $R_\mathrm{ffr}$ (p.u.)")
ax.grid(False)
tag(ax, "a", "best objective for each inertia and reserve")

# ------------------------------------------------------------------ (b) convergence
ax = axs[1]


def best(h, n0=0, b0=np.inf):
    n, b = [], []
    for q in h:
        if q["viol"] <= FEAS and q["J"] < b0:
            b0 = q["J"]; n.append(n0 + q["sims"]); b.append(b0)
    return n, b, b0


def curve(n, b, end, **k):
    n, b = np.r_[n, end], np.r_[b, b[-1]]
    ax.plot(n, b, drawstyle="steps-post", **k)
    ax.plot(n[-1], b[-1], "o", ms=3.6, color=k["color"], zorder=k.get("zorder", 3) + 1, clip_on=False)


def multi(runs, sims):
    N, B, b0, n0 = [], [], np.inf, 0
    for r, s in zip(runs, sims):
        n, b, b0 = best(r["hist"], n0, b0)
        N += n; B += b; n0 += s
    return N, B, n0


J = lambda f: json.load(open(f"results/e2_{f}.json"))
d = J("de"); n, b, _ = best(d["hist"]); curve(n, b, d["sims"], color=MAGENTA, ls=(0, (6, 1.5, 1.2, 1.5)), zorder=2)
d = J("cobyla"); n, b, _ = best(d["hist"]); curve(n, b, d["sims"], color=GREEN, ls=(0, (1.2, 1.4)), zorder=3)
d = J("fd"); n, b, _ = best(d["hist"]); curve(n, b, d["sims"], color=BLACK, zorder=3)
n, b, _ = multi(paths["ve_naive"], [r["sims"] for r in naive_final]); curve(n, b, sum(r["sims"] for r in naive_final), color=RED, ls=DASH, zorder=4)
n, b, e = multi(paths["ve"], [r["sims"] for r in paths["ve"]]); curve(n, b, e, color=BLUE, lw=1.8, zorder=5)
print("multi-start event-aware", list(zip(n, np.round(b, 4))), e)
ax.set_xscale("log"); ax.set_xlim(15, 2300); ax.set_ylim(0.075, 0.165)
ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000]); ax.set_xticklabels(["20", "50", "100", "200", "500", "1000", "2000"])
ax.minorticks_off(); ax.set_yticks([0.08, 0.10, 0.12, 0.14, 0.16])
ax.set_xlabel("simulations"); ax.set_ylabel("best feasible objective")
note(ax, 318, 0.0829, "event-aware (proposed),\nfive starts", color=BLUE, ha="left", va="center")
note(ax, 172, 0.1168, "without event terms,\nfive starts", color=RED, ha="left", va="top")
note(ax, 200, 0.1272, "finite differences", color=BLACK, ha="left", va="center")
note(ax, 51, 0.1295, "COBYLA", color=GREEN, ha="left", va="center")
note(ax, 640, 0.153, "differential evolution", color=MAGENTA, ha="left", va="center")
tag(ax, "b", "progress of the solvers")
fig.savefig(f"{OUT}/figs/fig_landscape.pdf")
