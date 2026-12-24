"""Level 2 figure: frequency and RoCoF of four designs after the islanding.

usage: python experiments/fig_responses.py <out_dir>
"""
import json, sys
import numpy as np

sys.path.insert(0, "experiments")
from figstyle import *
from matplotlib.lines import Line2D

plt = use(sys.argv[1])
OUT = sys.argv[1]
T = json.load(open("results/e8_microgrid_traces.json"))
D = [("initial", "initial design", BLACK, (0, (1.2, 1.4)), 1.5), ("local", "inertia design", GREEN, (0, (6, 1.5, 1.2, 1.5)), 1.4),
     ("robust12", "robust design, $N=12$ (proposed)", MAGENTA, (0, (4, 1.8)), 1.6), ("multistart", "reserve design (proposed)", BLUE, "-", 1.4)]
fig, axs = plt.subplots(1, 3, figsize=(W2, 1.80), gridspec_kw=dict(wspace=0.30))
fig.subplots_adjust(left=0.055, right=0.995)
for k, l, c, ls, lw in D:
    d = T[f"{k}|unintentional_islanding"]
    t, f, P = (np.array(d[a]) for a in ("t", "f", "P"))
    n = int(round(0.1 / (t[1] - t[0])))
    r = np.abs(f[n:] - f[:-n]) / 0.1
    s = 1e3 * (t - 0.2)
    axs[0].plot(t - 0.2, f, color=c, ls=ls, lw=lw)
    axs[1].plot(s, f, color=c, ls=ls, lw=lw)
    ev = [1e3 * (e[0] - 0.2) for e in d["events"] if e[1] == "ffr_trigger_on"][0]
    if k != "initial":
        axs[1].plot(ev, 49.8, "o", ms=4.6, mfc="white", mec=c, mew=1.1, zorder=6)
    axs[2].plot(s[n:], r, color=c, ls=ls, lw=lw)
    print(k, "min f", f.min(), "max RoCoF", r.max())
ax = axs[0]
ax.axhline(49, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1); note(ax, 0.42, 49.015, "limit", ha="left", va="bottom")
ax.set_xlim(-0.1, 2.0); ax.set_ylim(48.88, 50.05); ax.set_yticks([49, 49.5, 50]); ax.set_xlabel("time after islanding (s)"); ax.set_ylabel("frequency (Hz)")
tag(ax, "a", "frequency")
ax = axs[1]
ax.axhline(49.8, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1); note(ax, 53, 49.79, "FFR threshold", ha="left", va="top")
ax.set_xlim(-10, 122); ax.set_ylim(49.55, 50.02); ax.set_yticks([49.6, 49.8, 50]); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("time after islanding (ms)"); ax.set_ylabel("frequency (Hz)")
tag(ax, "b", "the first 100 ms")
ax = axs[2]
ax.axhline(2, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1); note(ax, -18, 2.1, "limit", ha="left", va="bottom")
ax.set_xlim(-20, 200); ax.set_ylim(0, 7.2); ax.set_yticks([0, 2, 4, 6]); ax.set_xticks([0, 50, 100, 150, 200])
ax.set_xlabel("time after islanding (ms)"); ax.set_ylabel(r"RoCoF over 100\,ms (Hz/s)")
tag(ax, "c", "RoCoF")
fig.legend([Line2D([], [], color=c, ls=ls, lw=lw) for _, _, c, ls, lw in D], [l for _, l, *_ in D], loc="upper center", ncol=4,
           bbox_to_anchor=(0.5, -0.085), fontsize=7.2, handlelength=2.6)
fig.savefig(f"{OUT}/figs/fig_responses.pdf")
