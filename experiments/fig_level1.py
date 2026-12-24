"""Level 1 figure: current limiting, sensitivity to the clearing time, gradient errors, critical clearing times.

usage: python experiments/fig_level1.py <out_dir>
"""
import json, sys
import numpy as np

sys.path.insert(0, "experiments")
from figstyle import *

plt = use(sys.argv[1])
OUT = sys.argv[1]
z = np.load("results/e8_smib.npz", allow_pickle=True)
t = z["t"]
fig, axs = plt.subplots(1, 4, figsize=(W2, 1.80), gridspec_kw=dict(wspace=0.42, width_ratios=[1, 1, 1.02, 0.92]))
fig.subplots_adjust(left=0.05, right=0.995)

ax = axs[0]
ax.axvspan(0.2, 0.35, color=SHADE, lw=0)
ax.axhline(1.25, color=GRAY, lw=0.8, ls=(0, (5, 3)))
ax.plot(t, z["iabs"], color=BLACK)
note(ax, 0.275, 0.07, "fault", ha="center", va="bottom")
note(ax, 1.48, 1.275, r"limit $I_{\max}$", ha="right", va="bottom")
t0, t1 = z["ev_t"][1], z["ev_t"][3]
ax.annotate("", xy=(t0, 0.33), xytext=(t1, 0.33), arrowprops=dict(arrowstyle="<|-|>,head_width=0.13,head_length=0.26", color=BLACK, lw=0.9, shrinkA=0, shrinkB=0))
note(ax, t1 + 0.04, 0.33, "limiter active", color=BLACK, ha="left", va="center")
ax.set_xlim(0, 1.5); ax.set_ylim(0, 1.45); ax.set_xticks([0, 0.5, 1, 1.5]); ax.set_yticks([0, 0.4, 0.8, 1.2])
ax.set_xlabel("time (s)"); ax.set_ylabel("converter current (p.u.)")
tag(ax, "a", "a fault activates the limiter")

ax = axs[1]
ax.plot(t, z["SxN_tc"][:, 0], color=RED, ls=(0, (4, 1.8)), zorder=2)
ax.plot(t, z["SxA_tc"][:, 0], color=BLUE, zorder=3)
k = np.r_[np.arange(230, 700, 40), np.arange(700, 1500, 100)]
ax.plot(t[k], z["FD_tc"][k, 0], "o", ms=3.2, mfc="white", mec=BLACK, mew=0.8, zorder=4)
note(ax, 2.98, 0.45, "zero at all times", color=RED, ha="right", va="bottom")
ax.set_xlim(0, 3); ax.set_xlabel("time (s)"); ax.set_ylabel(r"$\partial\delta/\partial t_\mathrm{c}$ (rad/s)")
tag(ax, "b", "effect of the clearing time")

ax = axs[2]
rows = [r for r in json.load(open("results/e1_sensitivity.json"))["rows"] if abs(r["h"] - 2e-3) < 1e-9]
P = [("t_c", r"$t_\mathrm{c}$"), ("Imax", r"$I_{\max}$"), ("Pref", r"$P^\star$"), ("M", "$M$"), ("D", "$D$"), ("nq", "$n_q$"), ("Xl", r"$X_\ell$")]
for i, (p, l) in enumerate(P):
    e = {r["method"]: r["rel_err"] for r in rows if r["param"] == p}
    ax.plot([e["event_aware"], e["continuous_only"]], [i, i], color=LIGHT, lw=1.0, zorder=1)
    ax.plot(e["continuous_only"], i, "s", ms=4.0, color=RED, zorder=3)
    ax.plot(e["event_aware"], i, "o", ms=4.4, color=BLUE, zorder=3)
ax.set_xscale("log"); ax.set_xlim(1e-9, 5); ax.set_xticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
ax.set_yticks(range(len(P))); ax.set_yticklabels([l for _, l in P]); ax.set_ylim(len(P) - 0.5, -0.6)
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
ax.set_xlabel("relative error")
tag(ax, "c", "gradient error by parameter")

ax = axs[3]
R = json.load(open("results/e5_emt.json"))["rows"]
a, b = [1e3 * r["cct_phasor"] for r in R], [1e3 * r["cct_emt"] for r in R]
x = np.arange(5)
ax.bar(x, b, width=0.62, color="white", edgecolor=BLACK, lw=0.9, zorder=2)
ax.plot(x, a, "o", ms=4.4, color=MAGENTA, zorder=4)
ax.set_xticks(x); ax.set_xticklabels([r["setting"][:2] for r in R]); ax.grid(axis="x", visible=False)
ax.set_ylabel("critical clearing time (ms)"); ax.set_xlabel("controller setting"); ax.set_ylim(0, 620)
note(ax, -0.35, 553, "bars: EMT", color=BLACK, ha="left", va="center")
note(ax, -0.35, 452, "dots: phasor model", color=MAGENTA, ha="left", va="center")
tag(ax, "d", "phasor model against EMT")

from matplotlib.lines import Line2D
h = [Line2D([], [], color=BLUE, marker="o", ms=4.2), Line2D([], [], color=RED, ls=(0, (4, 1.8)), marker="s", ms=3.8),
     Line2D([], [], color="none", marker="o", ms=3.4, mfc="white", mec=BLACK, mew=0.8)]
fig.legend(h, ["event-aware (proposed)", "without event terms", "finite differences"], loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.085), fontsize=7.2)
fig.savefig(f"{OUT}/figs/fig_level1.pdf")
