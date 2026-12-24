"""Level 2 figure: RoCoF distribution, violation rates and cost of the robust designs over 1000 test scenarios.

usage: python experiments/fig_robust.py <out_dir>
"""
import glob, json, sys
import numpy as np

sys.path.insert(0, "experiments")
from figstyle import *
from matplotlib.lines import Line2D

plt = use(sys.argv[1])
OUT = sys.argv[1]
rows = lambda k: sum((json.load(open(f"results/e4_test_{k}_{o}.json"))["rows"] for o in (0, 500)), [])
E4, E11 = json.load(open("results/e4_summary.json")), json.load(open("results/e11_summary.json"))
fig, axs = plt.subplots(1, 3, figsize=(W2, 1.80), gridspec_kw=dict(wspace=0.30))
fig.subplots_adjust(left=0.055, right=0.995)

ax = axs[0]
ST = [("rob3", MAGENTA, (0, (1.2, 1.4)), 1.3), ("rob6", MAGENTA, (0, (4, 1.8)), 1.3), ("rob12", MAGENTA, "-", 1.5), ("det", BLUE, "-", 1.5)]
for k, c, ls, lw in ST:
    r = np.sort([q["vals"]["isl_rocof"] for q in rows(k)])
    p = 100 * (1 - np.arange(len(r)) / len(r))          # share of scenarios with a RoCoF of at least r
    ax.plot(np.r_[1.5, r], np.r_[100, p], color=c, ls=ls, lw=lw)
    ax.plot(r[-1], p[-1], "o", ms=3.2, color=c, clip_on=False, zorder=5)
    print(k, "above 2 Hz/s:", np.mean(r > 2) * 100, "max", r[-1])
ax.axvline(2, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1); note(ax, 1.94, 0.14, "limit", ha="right", va="bottom", rotation=90)
note(ax, 4.45, 14, "reserve design\n(proposed)", color=BLUE, ha="left", va="center")
note(ax, 2.07, 0.125, "$N=12$", color=MAGENTA, ha="left", va="bottom", fontsize=6.2)
note(ax, 4.55, 0.17, "$N=3$", color=MAGENTA, ha="left", va="center")
note(ax, 4.15, 0.95, "robust\n(proposed)", color=MAGENTA, ha="left", va="center")
ax.set_yscale("log"); ax.set_xlim(1.5, 7.4); ax.set_ylim(0.1, 110); ax.set_xticks([2, 3, 4, 5, 6, 7])
ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"]); ax.minorticks_off()
ax.set_xlabel("maximum RoCoF (Hz/s)"); ax.set_ylabel(r"scenarios above (\%)")
tag(ax, "a", "RoCoF over 1000 scenarios")

ax = axs[1]
P = {1: [("det", E4["det"])], 3: [(1000, E4["rob3"])], 6: [(1000, E4["rob6"])], 12: [(1000, E4["rob12"])], 24: []}
s24 = json.load(open("results/e11_rob24_s1000.json"))
from scipy.stats import beta
ci = lambda k, n=1000: (beta.ppf(.025, k, n - k + 1), beta.ppf(.975, k + 1, n - k))
P[24].append((1000, dict(p=s24["viol_rate"], lo=ci(s24["k_viol"])[0], hi=ci(s24["k_viol"])[1], J=s24["J_test"])))
for n in ("3", "12", "24"):
    P[int(n)] += [(q["seed"], q) for q in E11[n]]
for i, n in enumerate((1, 3, 6, 12, 24)):
    q = sorted(P[n], key=lambda a: a[1]["p"])
    for j, (s, v) in enumerate(q):
        x = i + 0.17 * (j - (len(q) - 1) / 2)
        c, m = (BLUE, "o") if n == 1 else (MAGENTA, "D")
        ax.plot([x, x], [100 * v["lo"], 100 * v["hi"]], color=c, lw=1.1, zorder=2)
        ax.plot(x, 100 * v["p"], m, ms=3.6 if m == "D" else 4.4, color=c, zorder=3)
        print(n, s, v["p"], v["J"])
ax.set_xticks(range(5)); ax.set_xticklabels(["1", "3", "6", "12", "24"]); ax.grid(axis="x", visible=False)
ax.set_xlim(-0.5, 4.5); ax.set_ylim(0, 75); ax.set_yticks([0, 20, 40, 60])
ax.set_xlabel("design scenarios $N$"); ax.set_ylabel(r"violation rate (\%)")
note(ax, 0.18, 67.9, "reserve design (proposed)", color=BLUE, ha="left", va="center")
note(ax, 1.42, 47, "robust (proposed), one point\nper sample of scenarios", color=MAGENTA, ha="left", va="center")
tag(ax, "b", r"violation rate, 95\,\% intervals")

ax = axs[2]
for n in P:
    for s, v in P[n]:
        c, m = (BLUE, "o") if n == 1 else (MAGENTA, "D")
        ax.plot(v["J"], 100 * v["p"], m, ms=4.4 if n == 1 else 3.8, color=c, mfc=c if n in (1, 12, 24) else "white", mew=1.0, zorder=3)
note(ax, 0.1067, 67.9, "reserve design (proposed)", color=BLUE, ha="left", va="center")
note(ax, 0.1262, 57, "robust (proposed)", color=MAGENTA, ha="left", va="center")
note(ax, 0.1282, 49.5, "$N=3$ and 6", color=MAGENTA, ha="left", va="center")
note(ax, 0.1282, 42, "$N=12$ and 24", color=MAGENTA, ha="left", va="center")
ax.plot(0.1269, 49.5, "D", ms=3.8, color=MAGENTA, mfc="white", mew=1.0); ax.plot(0.1269, 42, "D", ms=3.8, color=MAGENTA, mew=1.0)
ax.set_xlabel("mean objective over the scenarios"); ax.set_ylabel(r"violation rate (\%)")
ax.set_ylim(0, 75); ax.set_yticks([0, 20, 40, 60]); ax.set_xlim(0.1025, 0.147)
tag(ax, "c", "price of robustness")
fig.savefig(f"{OUT}/figs/fig_robust.pdf")
