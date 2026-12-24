"""Microgrid gradients: slopes of two indicators, errors by function, and error against the step size.

usage: python experiments/fig_gradcheck.py <out_dir>
"""
import json, sys
import numpy as np

sys.path.insert(0, "experiments")
from figstyle import *
from matplotlib.lines import Line2D

plt = use(sys.argv[1])
OUT = sys.argv[1]
S = json.load(open("results/e26_indicator_slices.json"))
fig, axs = plt.subplots(1, 4, figsize=(W2, 1.84), gridspec_kw=dict(wspace=0.47, width_ratios=[1, 1, 1.2, 1.05]))
fig.subplots_adjust(left=0.055, right=0.995)
ARW = dict(arrowstyle="-|>,head_width=0.13,head_length=0.26", lw=0.8, shrinkA=0, shrinkB=1)


def slope(ax, key, half, ylab, title, letter):
    q = S[key]
    M, v, M0 = np.array(q["M"]), np.array(q["value"]), q["M0"]
    v0 = np.interp(M0, M, v)
    ax.plot(M, v, color=GRAY, lw=3.2, alpha=0.45, zorder=2)
    d = np.array([-half, half])
    ax.plot(M0 + d, v0 + q["slope"]["ve_naive"] * d, color=RED, ls=(0, (4, 1.8)), zorder=3)
    ax.plot(M0 + d, v0 + q["slope"]["ve"] * d, color=BLUE, zorder=4)
    ax.plot(M0, v0, "o", ms=4.6, mfc="white", mec=BLACK, mew=1.0, zorder=5)
    ax.set_xlabel("virtual inertia $M$ (s)"); ax.set_ylabel(ylab)
    tag(ax, letter, title)
    return M0, v0


M0, v0 = slope(axs[0], "nadir", 4.2, "nadir (Hz)", "nadir after islanding", "a")
ax = axs[0]; ax.set_xlim(6, 20); ax.set_ylim(49.735, 49.855); ax.set_yticks([49.74, 49.78, 49.82]); ax.set_xticks([8, 12, 16, 20])
M0, v0 = slope(axs[1], "rocof", 4.2, "maximum RoCoF (Hz/s)", "RoCoF after islanding", "b")
ax = axs[1]; ax.set_xlim(4, 18); ax.set_ylim(1.4, 3.0); ax.set_yticks([1.5, 2.0, 2.5, 3.0]); ax.set_xticks([4, 8, 12, 16])

ax = axs[2]
G = json.load(open("results/e2_gradcheck_perfunction.json"))
F = [("J", "objective"), ("isl_nadir", r"nadir \raisebox{.1ex}{(1)}"), ("isl_rocof", "RoCoF (1)"), ("fisl_nadir", "nadir (2)"),
     ("fisl_zenith", "zenith (2)"), ("fisl_vrec", "voltage (2)"), ("pvf_vrec", "voltage (3)"), ("pvf_settle", "settling (3)")]
for i, (k, l) in enumerate(F):
    for j, g in enumerate(G):
        n = g["names"].index(k)
        dy = (j - 1) * 0.24
        small = g["ref"][n] < 1e-4                     # gradient numerically zero: relative error not meaningful
        if small:
            continue
        ax.plot(g["e_vn"][n], i + dy, "s", ms=3.2, color=RED, zorder=3)
        ax.plot(g["e_ve"][n], i + dy, "o", ms=3.6, color=BLUE, zorder=4)
    if i:
        ax.axhline(i - 0.5, color=LIGHT, lw=0.4, zorder=1)
ax.axvline(1, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1)
note(ax, 0.75, 6.1, r"100\,\%", ha="right", va="center")
ax.set_xscale("log"); ax.set_xlim(2e-11, 3e2); ax.set_xticks([1e-10, 1e-7, 1e-4, 1e-1, 100])
ax.set_yticks(range(len(F))); ax.set_yticklabels([l.replace(r"\raisebox{.1ex}{(1)}", "(1)") for _, l in F]); ax.set_ylim(len(F) - 0.5, -0.5)
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0); ax.set_xlabel("relative gradient error")
tag(ax, "c", "error by function")

ax = axs[3]
E = sorted((r for r in json.load(open("results/e29_jump_conditions.json")) if r["point"] == "u2"), key=lambda r: r["h"])
hs = np.array([1e3 * r["h"] for r in E])
for k, c, m, ls in (("none", RED, "s", (0, (4, 1.8))), ("jump", MAGENTA, "^", (0, (6, 1.5, 1.2, 1.5))), ("proposed", BLUE, "o", "-")):
    ax.plot(hs, [r[k] for r in E], color=c, ls=ls, marker=m, ms=3.8, zorder=3)
note(ax, 8, 0.10, "without event terms", color=RED, ha="right", va="center")
note(ax, 0.5, 7e-6, "jump conditions", color=MAGENTA, ha="left", va="center")
note(ax, 0.5, 5e-10, "event-aware (proposed)", color=BLUE, ha="left", va="center")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(hs); ax.set_xticklabels([f"{v:g}" for v in hs]); ax.minorticks_off()
ax.set_xlim(0.44, 9.2); ax.set_ylim(1e-10, 1); ax.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
ax.set_xlabel("step size $h$ (ms)"); ax.set_ylabel("relative error of sensitivities")
tag(ax, "d", "error against the step")

h = [Line2D([], [], color=GRAY, lw=3.2, alpha=0.45), Line2D([], [], color=BLUE, marker="o", ms=3.8),
     Line2D([], [], color=RED, ls=(0, (4, 1.8)), marker="s", ms=3.4)]
fig.legend(h, ["simulated", "event-aware (proposed)", "without event terms"], loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.085), fontsize=7.2)
fig.savefig(f"{OUT}/figs/fig_gradcheck.pdf")
