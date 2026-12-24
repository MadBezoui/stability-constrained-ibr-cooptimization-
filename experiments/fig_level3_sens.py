"""39-bus system, sensitivities: network, activity of the current limiters after the fault, sensitivities through these events, and
errors by parameter.

usage: python experiments/fig_level3_sens.py <out_dir>
"""
import json, sys
import numpy as np

sys.path.insert(0, "."); sys.path.insert(0, "experiments")
from figstyle import *
from varsens.paths import PNNL_RAW
from varsens.models.psse_raw import read_raw

plt = use(sys.argv[1])
OUT = sys.argv[1]
SG, GFM, GFL = (31, 32, 39), (30, 35, 36, 37), (33, 34, 38)
TC = 0.6                                                     # clearing instant (s)
DASH = (0, (4, 1.8))
S = json.load(open("results/e30_c3_sensitivities.json"))
H = 2.26
fig = plt.figure(figsize=(W2, H))


def axes(x, y, w, h):                                        # inches
    return fig.add_axes([x / W2, y / H, w / W2, h / H])


Y0, HP = 0.36, 1.69
top = lambda ax, s, t, x=0.0: ax.text(x, 1.03, r"\textbf{(%s)}~~%s" % (s, t), transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)

# ------------------------------------------------------------------ (a) network
ax = axes(0.0, Y0 - 0.30, 1.98, HP + 0.30)
xy = {int(k): np.array(v) for k, v in json.load(open("data/layout/ieee39_layout.json"))["xy"].items()}
net = read_raw(PNNL_RAW)
for b in net["branches"]:
    p, q = xy[b["i"]], xy[b["j"]]
    trip = {b["i"], b["j"]} == {16, 17}
    ax.plot([p[0], q[0]], [p[1], q[1]], color=RED if trip else "#888888", lw=1.5 if trip else 0.8, ls=(0, (2, 1.2)) if trip else "-", zorder=1)
for k, p in xy.items():
    if k not in SG + GFM + GFL:
        ax.plot(*p, "o", ms=2.8, color=BLACK, zorder=2)
for s, m, mfc, mec, sz in ((SG, "o", "white", BLACK, 7.4), (GFM, "s", BLUE, BLUE, 6.6), (GFL, "s", "white", BLUE, 6.4)):
    for k in s:
        ax.plot(*xy[k], m, ms=sz, mfc=mfc, mec=mec, mew=1.2, zorder=3)
OFF = {30: (0.80, -0.28), 31: (0.0, 0.66), 32: (0.80, 0), 33: (-0.05, 0.66), 34: (0.1, -0.68), 35: (0.80, 0.05), 36: (-0.80, 0), 37: (-0.80, -0.05),
       38: (-0.80, 0), 39: (0.80, 0)}
for k, (dx, dy) in OFF.items():
    ax.text(xy[k][0] + dx, xy[k][1] + dy, str(k), fontsize=6.6, ha="center", va="center")
ax.plot(*xy[32], "x", ms=9, color=RED, mew=1.5, zorder=5)
b = xy[16] + np.array([0.18, 0.18])
bolt = np.array([[0, 0], [-0.28, 0.62], [0.02, 0.56], [-0.08, 1.15], [0.52, 0.36], [0.2, 0.40], [0.42, 0.0]]) * 0.9
ax.fill(b[0] + bolt[:, 0], b[1] + bolt[:, 1], color=RED, lw=0, zorder=6)
ax.text(b[0] + 0.60, b[1] + 0.52, "fault", color=RED, fontsize=6.6, ha="left", va="center")
ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-4.0, 7.6); ax.set_ylim(-11.5, 0.5)
for i, (m, mfc, mec, l) in enumerate((("o", "white", BLACK, "synchronous"), ("s", BLUE, BLUE, "GFM"), ("s", "white", BLUE, "GFL"))):
    x = (-3.5, 1.5, 4.1)[i]
    ax.plot(x, -11.1, m, ms=4.8, mfc=mfc, mec=mec, mew=1.0); ax.text(x + 0.45, -11.1, l, fontsize=6.8, ha="left", va="center")
fig.text(0.02 / W2, (Y0 + HP * 1.03) / H, r"\textbf{(a)}~~case C3, 65\,\% converters", ha="left", va="bottom", fontsize=7.5)

# ------------------------------------------------------------------ (b) intervals during which each converter is at its current limit
ax = axes(2.48, Y0, 1.22, HP)
rows = [("gfm", i, b) for i, b in enumerate(S["gfm"])] + [("gfl", i, b) for i, b in enumerate(S["gfl"])]
for r, (kind, i, bus) in enumerate(rows):
    on = None
    for t, n in S["events"]:
        if n == f"{kind}{i}_limit_on":
            on = t
        elif n == f"{kind}{i}_limit_off" and on is not None:
            ax.barh(r, 1e3 * (t - on), left=1e3 * (on - TC), height=0.62, color=BLACK, lw=0, zorder=3); on = None
ax.axvspan(-100, 0, color=SHADE, lw=0, zorder=0)
ax.text(-50, -0.72, "fault", color=GRAY, fontsize=6.6, ha="center", va="center")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{k.upper()} {b}" for k, _, b in rows]); ax.tick_params(axis="y", length=0)
ax.set_ylim(len(rows) - 0.4, -1.1); ax.set_xlim(-130, 300); ax.set_xticks([-100, 0, 100, 200, 300]); ax.grid(axis="y", visible=False)
ax.set_xlabel("time after clearing (ms)")
top(ax, "b", "current limiting after the fault", x=-0.36)

# ------------------------------------------------------------------ (c) sensitivities through the events
T = S["traces"]
t = np.array(T["t"]) - TC
k = np.array(T["outside"])
pick = np.r_[[i for i in range(len(t)) if k[i] and t[i] < 0.0][-60::30], np.searchsorted(t, [0.30, 0.36, 0.42, 0.50, 0.60, 0.72, 0.86, 1.02, 1.2, 1.4, 1.6, 1.8, 2.0])]
g = 0.12
for q, (key, sc, yl, yt, lab) in enumerate((("angle", 1.0, None, None, "angle of plant 30\n(rad/p.u.)"), ("freq", 1e3, None, None, "COI frequency\n(mHz/p.u.)"))):
    ax = axes(4.32, Y0 + (1 - q) * (HP + g) / 2, 1.22, (HP - g) / 2)
    ax.plot(t, sc * np.array(T["none"][key]), color=RED, ls=DASH, lw=1.2, zorder=3)
    ax.plot(t, sc * np.array(T["event_aware"][key]), color=BLUE, lw=1.3, zorder=4)
    ax.plot(t[pick], sc * np.array(T["fd"][key])[pick], "o", ms=3.0, mfc="white", mec=BLACK, mew=0.8, ls="none", zorder=5)
    ax.set_xlim(-0.2, 2.1); ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0]); ax.set_ylabel(lab, fontsize=6.8); ax.yaxis.set_label_coords(-0.27, 0.5)
    if q == 0:
        ax.set_xticklabels([]); top(ax, "c", r"effect of set-point $P^\star_{35}$", x=-0.42)
        ax.texts[-1].set_y(1.03 * HP / ((HP - g) / 2) - (HP + g) / (HP - g))
    else:
        ax.set_xlabel("time after clearing (s)")

# ------------------------------------------------------------------ (d) errors by type of parameter
ax = axes(5.98, Y0, 1.16, HP)
ROW = [("P_", r"$P^\star$"), ("M_", "$M$"), ("D_", "$D$"), ("nq_", "$n_q$"), ("kL", "load")]
for r, (pre, _) in enumerate(ROW):
    R = [x for x in S["rows"] if x["param"].startswith(pre)]
    for i, x in enumerate(R):
        dy = (i - (len(R) - 1) / 2) * 0.17
        ax.plot(x["none"], r + dy, "s", ms=3.4, color=RED, zorder=3); ax.plot(x["event_aware"], r + dy, "o", ms=3.8, color=BLUE, zorder=4)
    if r:
        ax.axhline(r - 0.5, color=LIGHT, lw=0.4, zorder=1)
ax.axvline(1, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1)
ax.set_xscale("log"); ax.set_xlim(2e-9, 2e1); ax.set_xticks([1e-8, 1e-4, 1]); ax.minorticks_off()
ax.set_yticks(range(len(ROW))); ax.set_yticklabels([l for _, l in ROW]); ax.set_ylim(len(ROW) - 0.5, -0.5); ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False); ax.set_xlabel("relative error")
top(ax, "d", "error by parameter", x=-0.16)

from matplotlib.lines import Line2D
h = [Line2D([], [], color=BLUE, marker="o", ms=3.8), Line2D([], [], color=RED, ls=DASH, marker="s", ms=3.4),
     Line2D([], [], color=BLACK, marker="o", mfc="white", mew=0.8, ms=3.4, ls="none")]
fig.legend(h, ["event-aware (proposed)", "without event terms", "finite differences"], loc="upper center", ncol=3, bbox_to_anchor=(0.78, 0.0), fontsize=7.2)
fig.savefig(f"{OUT}/figs/fig_level3_sens.pdf")
