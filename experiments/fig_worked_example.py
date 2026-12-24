"""Worked example of Section II (closed form): FFR trigger after an islanding, without damping.

M dw/dt = -dP before the trigger and R - dP after it; the trigger fires when w falls to 1 - db.
usage: python experiments/fig_worked_example.py <out_dir>
"""
import sys
import numpy as np

sys.path.insert(0, "experiments")
from figstyle import *

plt = use(sys.argv[1])
OUT = sys.argv[1]
F0, dP, R, db, M = 50.0, 0.5, 0.6, 0.004, 4.0


def tau(M):
    return M * db / dP


def freq(t, M):
    return F0 * (1 - np.where(t < tau(M), dP * t / M, db - (R - dP) * (t - tau(M)) / M))


def sens(t, M, event):
    """Fixed-time sensitivity of the frequency to M (Hz per s), with or without the event term."""
    before = dP * t / M ** 2
    jump = -(R / M) * db / dP if event else 0.0
    after = dP * tau(M) / M ** 2 + jump - (R - dP) * (t - tau(M)) / M ** 2
    return F0 * np.where(t < tau(M), before, after)


t = np.linspace(0, 0.1, 2001)
t0 = tau(M)
fig, axs = plt.subplots(2, 1, figsize=(W1, 2.75), sharex=True, gridspec_kw=dict(hspace=0.30, height_ratios=[1.05, 1]))

ax = axs[0]
M2 = 5.0
ax.axhline(F0 * (1 - db), color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1)
ax.plot(1e3 * t, freq(t, M), color=BLACK, zorder=3)
ax.plot(1e3 * t, freq(t, M2), color=BLACK, lw=1.2, ls=(0, (4, 1.8)), zorder=3)
for m, fc in ((M, BLUE), (M2, "white")):
    ax.plot([1e3 * tau(m)], [F0 * (1 - db)], "o", ms=5, mfc=fc, mec=BLUE, mew=1.1, zorder=5)
ax.annotate("", xy=(1e3 * tau(M2) + 0.4, 49.781), xytext=(1e3 * t0 - 0.4, 49.781),
            arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=BLUE, lw=1.3, shrinkA=0, shrinkB=0))
note(ax, 1e3 * tau(M2) + 1.8, 49.7795, r"the trigger moves by $(\mathrm{d}\tau/\mathrm{d}M)\,\Delta M$", color=BLUE, ha="left", va="center")
note(ax, 1.0, 49.804, "FFR threshold", ha="left", va="bottom")
note(ax, 82, 49.872, r"$M=4$\,s", color=BLACK, ha="right", va="bottom")
note(ax, 84, 49.838, r"$M=5$\,s", color=BLACK, ha="left", va="top")
ax.set_ylabel("frequency (Hz)")
ax.set_ylim(49.765, 50.012); ax.set_yticks([49.8, 49.9, 50.0])
tag(ax, "a", "frequency: more inertia delays the reserve")

ax = axs[1]
ax.axhline(0, color=GRAY, lw=0.6, zorder=1)
S1, S0 = 1e3 * sens(t, M, True), 1e3 * sens(t, M, False)
b, a = t < t0, t >= t0
ax.plot(1e3 * t[a], S0[a], color=RED, ls=(0, (4, 1.8)), zorder=3)
ax.plot(1e3 * t[b], S1[b], color=BLUE, zorder=4)
ax.plot(1e3 * t[a], S1[a], color=BLUE, zorder=4)
e = 1e-4
tt = np.r_[np.arange(0.004, 0.1, 0.008)]
FD = 1e3 * (freq(tt, M + e) - freq(tt, M - e)) / (2 * e)
ax.plot(1e3 * tt, FD, "o", ms=3.6, mfc="white", mec=BLACK, mew=0.8, zorder=5)
ax.annotate("", xy=(1e3 * t0, S1[a][0] + 1), xytext=(1e3 * t0, S0[a][0] - 1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=BLUE, lw=1.3, shrinkA=0, shrinkB=0))
note(ax, 1e3 * t0 + 1.8, 14, r"jump $(\dot\omega^--\dot\omega^+)\,\mathrm{d}\tau/\mathrm{d}M$", color=BLUE, ha="left", va="center")
note(ax, 100, 51.2, "without event terms", color=RED, ha="right", va="bottom")
note(ax, 100, -10.5, r"event-aware (proposed)", color=BLUE, ha="right", va="bottom")
ax.plot([3.0], [-27], "o", ms=3.6, mfc="white", mec=BLACK, mew=0.8, zorder=5)
note(ax, 5.2, -27, "finite differences", color=BLACK, ha="left", va="center")
ax.set_ylabel(r"$\partial\omega/\partial M$ (mHz/s)")
ax.set_xlabel("time after islanding (ms)")
ax.set_xlim(0, 100); ax.set_ylim(-38, 58); ax.set_yticks([-25, 0, 25, 50])
tag(ax, "b", "its sensitivity to inertia changes sign")
fig.align_ylabels(axs)
fig.savefig(f"{OUT}/figs/fig_example.pdf")
print("tau", 1e3 * t0, "before", S1[b][-1], "after", S1[a][0], "no event at 100 ms", S0[-1], "event-aware at 100 ms", S1[-1])
