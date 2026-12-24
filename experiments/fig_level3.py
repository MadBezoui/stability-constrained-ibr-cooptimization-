"""39-bus system, designs: response to the generator trip and to the fault, and limiter cycling against the step size.

usage: python experiments/fig_level3.py <out_dir>
"""
import json, sys
import numpy as np

sys.path.insert(0, "experiments")
from figstyle import *

plt = use(sys.argv[1])
OUT = sys.argv[1]
TF, TC = 0.5, 0.1
fig, axs = plt.subplots(1, 3, figsize=(W2, 1.84), gridspec_kw=dict(wspace=0.27))
fig.subplots_adjust(left=0.055, right=0.995)

# ------------------------------------------------------------------ (a) COI frequency after the trip of generator 32
R = json.load(open("results/e8_ieee39_C3.json"))["res3"]
ax = axs[0]
for k, c in (("initial", BLACK), ("optimised", BLUE)):
    ax.plot(np.array(R[k]["t"]) - TF, R[k]["f"], color=c)
ax.axhline(59.6, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1); note(ax, 7.4, 59.606, "limit", ha="right", va="bottom")
note(ax, 7.4, 59.80, "initial design, $J=4.39$", color=BLACK, ha="right", va="bottom")
note(ax, 7.4, 59.735, "frequency-only design, $J=1.81$", color=BLUE, ha="right", va="bottom")
ax.set_xlim(-0.3, 7.5); ax.set_ylim(59.57, 60.02); ax.set_yticks([59.6, 59.7, 59.8, 59.9, 60.0]); ax.set_xticks([0, 2, 4, 6])
ax.set_xlabel("time after the trip (s)"); ax.set_ylabel("COI frequency (Hz)")
tag(ax, "a", "trip of generator 32")

# ------------------------------------------------------------------ (b) angles after the fault
A = json.load(open("results/e27_c3_angles.json"))
ax = axs[1]
for k, c in (("frequency_only", BLUE), ("initial", BLACK)):
    t = np.array(A[k]["t"]) - TF - TC
    for d in A[k]["dev"]:
        ax.plot(t, d, color=c, lw=1.0)
ax.axhline(np.pi, color=GRAY, lw=0.8, ls=(0, (5, 3)), zorder=1); note(ax, 0.99, np.pi + 0.15, r"$\pi$", ha="right", va="bottom")
note(ax, 0.99, 1.05, "initial design", color=BLACK, ha="right", va="center")
note(ax, -0.12, 7.6, "frequency-\nonly design", color=BLUE, ha="left", va="center")
ax.set_xlim(-0.15, 1.0); ax.set_ylim(-4, 9); ax.set_yticks([-3, 0, 3, 6, 9]); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("time after clearing (s)"); ax.set_ylabel("angle to the COI (rad)")
tag(ax, "b", "fault at bus 16")

# ------------------------------------------------------------------ (c) lowest load voltage of the initial design, three step sizes
H = json.load(open("results/e13b_initial_h_traces.json"))
box = axs[2].get_position(); axs[2].remove()
g = 0.05
hh = (box.height - 2 * g) / 3
for i, (k, l) in enumerate((("0.005", "5"), ("0.0025", "2.5"), ("0.00125", "1.25"))):
    ax = fig.add_axes([box.x0, box.y0 + (2 - i) * (hh + g), box.width, hh])
    ax.plot(np.array(H[k]["t"]) - TF - TC, H[k]["V"], color=BLACK, lw=0.6)
    ax.set_xlim(-0.15, 1.8); ax.set_ylim(0, 1.06); ax.set_yticks([0, 1]); ax.set_xticks([0, 0.5, 1.0, 1.5])
    note(ax, 1.78, 0.10, rf"step $h={l}$\,ms", color=BLACK, ha="right", va="bottom")
    if i < 2:
        ax.set_xticklabels([])
    if i == 1:
        ax.set_ylabel("lowest load voltage (p.u.)", labelpad=5)
ax.set_xlabel("time after clearing (s)")
fig.text(box.x0, box.y1 + 0.03 * box.height, r"\textbf{(c)}~~initial design, fault at bus 16", ha="left", va="bottom", fontsize=7.5)
fig.savefig(f"{OUT}/figs/fig_level3.pdf")
